"""S0 GPU spike (gate G0a): how many agent samples per second can this GPU train?

Throwaway code. It runs recurrent PPO on synthetic observations of the planned shape
(docs/v2/design.md sections 12 and 14): a GRU policy with four action heads, a separate
GRU value network, rollouts with a CPU round trip per decision, GAE, and a clipped update
over whole sequences. No game is simulated, so the result is the ceiling the trainer
sets, before the engine's own cost.

Run from the repository root with the V2 environment:
    C:/Users/light/.venvs/lanesim/Scripts/python.exe v2/spikes/gpu_ppo_spike.py
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from toy_backend import load

VERBS, DIRS, DISTS, UNITS = 10, 32, 8, 64
USES_DIR = torch.tensor([0, 0, 1, 0, 1, 1, 1, 1, 0, 0], dtype=torch.bool)
USES_DIST = torch.tensor([0, 0, 1, 0, 1, 1, 1, 0, 0, 0], dtype=torch.bool)
USES_UNIT = torch.tensor([0, 0, 0, 1, 0, 0, 0, 0, 1, 0], dtype=torch.bool)


class Policy(nn.Module):
    def __init__(self, obs_dim, hidden):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(obs_dim, 2 * hidden), nn.ReLU(), nn.Linear(2 * hidden, hidden), nn.ReLU())
        self.gru = nn.GRU(hidden, hidden)
        self.verb = nn.Linear(hidden, VERBS)
        self.verb_emb = nn.Embedding(VERBS, hidden)
        self.dir = nn.Linear(hidden, DIRS)
        self.dist = nn.Linear(hidden, DISTS)
        self.unit = nn.Linear(hidden, UNITS)

    def core(self, obs, h):
        return self.gru(self.enc(obs), h)

    def dists(self, x, verb_mask, verb=None):
        logits = self.verb(x).masked_fill(~verb_mask, -1e9)
        verb_d = torch.distributions.Categorical(logits=logits)
        if verb is None:
            verb = verb_d.sample()
        y = x + self.verb_emb(verb)
        heads = [torch.distributions.Categorical(logits=f(y)) for f in (self.dir, self.dist, self.unit)]
        return verb, verb_d, heads


def log_prob_entropy(verb, verb_d, heads, params):
    used = [USES_DIR.to(verb.device)[verb], USES_DIST.to(verb.device)[verb], USES_UNIT.to(verb.device)[verb]]
    logp, ent = verb_d.log_prob(verb), verb_d.entropy()
    for d, a, u in zip(heads, params, used):
        logp = logp + d.log_prob(a) * u
        ent = ent + d.entropy() * u
    return logp, ent


class Value(nn.Module):
    def __init__(self, obs_dim, hidden):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(obs_dim, 2 * hidden), nn.ReLU(), nn.Linear(2 * hidden, hidden), nn.ReLU())
        self.gru = nn.GRU(hidden, hidden)
        self.out = nn.Linear(hidden, 1)

    def forward(self, obs, h):
        x, h = self.gru(self.enc(obs), h)
        return self.out(x).squeeze(-1), h


def run(cfg, device):
    B, T, O, H = cfg["agents"], cfg["steps"], cfg["obs_dim"], cfg["hidden"]
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    pi, vf = Policy(O, H).to(device), Value(O, H).to(device)
    opt = torch.optim.Adam(list(pi.parameters()) + list(vf.parameters()), lr=3e-4)
    n_params = sum(p.numel() for p in pi.parameters()) + sum(p.numel() for p in vf.parameters())

    # The engine will write observations into CPU arrays. A pool of pre-made arrays stands in
    # for it, so the CPU-to-GPU copy is timed but random-number generation is not.
    pool = [torch.from_numpy(rng.standard_normal((B, O), dtype=np.float32)).pin_memory() for _ in range(8)]
    mask_cpu = torch.from_numpy(rng.random((B, VERBS)) < 0.8)
    mask_cpu[:, 0] = True
    mask_cpu = mask_cpu.pin_memory()

    # With --engine, the toy engine from the batching spike supplies observations and
    # rewards, so the loop includes real stepping on engine threads beside the GPU work.
    engine = None
    if cfg.get("engine"):
        lanesim_spike = load(cfg["backend"])
        engine = lanesim_spike.Batch(B // 2, cfg["engine"], 8100 * 4)
        e_obs = np.zeros((B // 2, 2, engine.obs_len), np.float32)
        e_final = np.zeros_like(e_obs)
        e_rew = np.zeros(B // 2, np.float32)
        e_done = np.zeros(B // 2, np.uint8)
        e_act = np.zeros((B // 2, 2), np.int8)
        tile = O // engine.obs_len
        engine_ticks = 0

    def engine_obs():
        return torch.from_numpy(e_obs.reshape(B, -1)).to(device).repeat(1, tile)

    obs_buf = torch.empty(T, B, O, device=device)
    mask_buf = torch.empty(T, B, VERBS, dtype=torch.bool, device=device)
    act_buf = torch.empty(T, B, 4, dtype=torch.long, device=device)
    logp_buf, val_buf, rew_buf = (torch.empty(T, B, device=device) for _ in range(3))
    gamma, lam = 0.99846, 0.95
    hp = torch.zeros(1, B, H, device=device)
    hv = torch.zeros(1, B, H, device=device)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    def checksum():
        return float(sum(p.detach().double().sum() for p in pi.parameters()))

    results, actions_seen = [], 0
    for it in range(cfg["warmup"] + cfg["iters"]):
        before = checksum()
        sync()
        t0 = time.perf_counter()
        hp0, hv0 = hp.clone(), hv.clone()
        with torch.no_grad():
            for t in range(T):
                obs = engine_obs() if engine else pool[(it * T + t) % len(pool)].to(device, non_blocking=True)
                mask = mask_cpu.to(device, non_blocking=True)
                x, hp = pi.core(obs.unsqueeze(0), hp)
                verb, verb_d, heads = pi.dists(x.squeeze(0), mask)
                params = [d.sample() for d in heads]
                logp, _ = log_prob_entropy(verb, verb_d, heads, params)
                v, hv = vf(obs.unsqueeze(0), hv)
                act = torch.stack([verb, *params], dim=-1)
                obs_buf[t], mask_buf[t], act_buf[t], logp_buf[t], val_buf[t] = obs, mask, act, logp, v.squeeze(0)
                act_np = act.cpu().numpy()  # the engine needs the commands on the CPU every decision
                actions_seen += int(act_np.shape[0])
                if engine:
                    e_act[:] = (act_np[:, 0] % 3 - 1).reshape(B // 2, 2)
                    engine_ticks += lanesim_spike.step(engine, e_act, e_obs, e_final, e_rew, e_done, 4)
                    rew_buf[t] = torch.from_numpy(np.repeat(e_rew, 2) * 0.01).to(device)
                else:
                    rew_buf[t] = torch.from_numpy((act_np[:, 0] == 3).astype(np.float32) * 0.01).to(device)
            last_obs = engine_obs() if engine else pool[0].to(device)
            last_v, _ = vf(last_obs.unsqueeze(0), hv)
            adv = torch.empty(T, B, device=device)
            gae = torch.zeros(B, device=device)
            nxt = last_v.squeeze(0)
            for t in reversed(range(T)):
                delta = rew_buf[t] + gamma * nxt - val_buf[t]
                gae = delta + gamma * lam * gae
                adv[t], nxt = gae, val_buf[t]
            ret = adv + val_buf
        sync()
        t1 = time.perf_counter()

        losses = []
        for _ in range(cfg["epochs"]):
            perm = torch.randperm(B, device=device)
            for idx in perm.chunk(cfg["minibatches"]):
                x, _ = pi.core(obs_buf[:, idx], hp0[:, idx])
                verb, verb_d, heads = pi.dists(x, mask_buf[:, idx], act_buf[:, idx, 0])
                logp, ent = log_prob_entropy(verb, verb_d, heads, [act_buf[:, idx, k] for k in (1, 2, 3)])
                v, _ = vf(obs_buf[:, idx], hv0[:, idx])
                a = adv[:, idx]
                a = (a - a.mean()) / (a.std() + 1e-8)
                ratio = (logp - logp_buf[:, idx]).exp()
                loss = (-torch.min(ratio * a, ratio.clamp(0.8, 1.2) * a).mean()
                        + 0.5 * (v - ret[:, idx]).pow(2).mean() - 0.01 * ent.mean())
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(list(pi.parameters()) + list(vf.parameters()), 0.5)
                opt.step()
                losses.append(loss.detach())
        final_loss = float(torch.stack(losses).mean())
        sync()
        t2 = time.perf_counter()

        assert np.isfinite(final_loss), "non-finite loss"
        assert checksum() != before, "the update did not change the policy"
        if it >= cfg["warmup"]:
            n = B * T
            results.append({"rollout_s": t1 - t0, "update_s": t2 - t1, "sps": n / (t2 - t0),
                            "rollout_sps": n / (t1 - t0), "update_sps": n * cfg["epochs"] / (t2 - t1)})

    assert actions_seen == B * T * (cfg["warmup"] + cfg["iters"]), "not every action reached the CPU"
    if engine:
        assert engine_ticks == (B // 2) * 4 * T * (cfg["warmup"] + cfg["iters"]), "the engine skipped ticks"
        assert engine.total_deaths() > 0, "the engine games never fought"
    med = lambda k: statistics.median(r[k] for r in results)
    return {**cfg, "params": n_params,
            "sps_median": med("sps"), "sps_min": min(r["sps"] for r in results), "sps_max": max(r["sps"] for r in results),
            "rollout_sps_median": med("rollout_sps"), "update_sps_median": med("update_sps"),
            "rollout_share": med("rollout_s") / (med("rollout_s") + med("update_s")),
            "step_ms": 1000 * med("rollout_s") / T,
            "peak_gpu_mb": torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/v2/spikes/gpu_ppo_spike.json")
    ap.add_argument("--quick", action="store_true", help="one small config, for a smoke test")
    ap.add_argument("--engine", action="store_true", help="step the toy engine inside the loop")
    ap.add_argument("--backend", choices=["rust", "cpp"], default="rust", help="which toy engine --engine uses")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = {"agents": 2048, "steps": 64, "obs_dim": 768, "hidden": 256, "epochs": 3, "minibatches": 4,
            "warmup": 2, "iters": 5}
    if args.engine:
        suffix = "_cpp" if args.backend == "cpp" else ""
        args.out = f"runs/v2/spikes/gpu_ppo_spike_engine{suffix}.json"
        with_engine = {**base, "backend": args.backend}
        configs = [{**base, "label": "no engine"}]
        configs += [{**with_engine, "engine": n, "label": f"engine x{n}"} for n in (5, 6, 12)]
        configs += [{**with_engine, "agents": 4096, "engine": 5, "label": "4096 engine x5"}]
    elif args.quick:
        configs = [{**base, "agents": 256, "steps": 16, "iters": 2, "warmup": 1, "label": "quick"}]
    else:
        configs = [{**base, "label": "primary"}]
        configs += [{**base, "agents": b, "label": f"agents {b}"} for b in (512, 1024, 4096, 8192)]
        configs += [{**base, "hidden": 512, "label": "hidden 512"},
                    {**base, "hidden": 128, "label": "hidden 128"},
                    {**base, "obs_dim": 1536, "label": "obs 1536"},
                    {**base, "epochs": 1, "label": "1 epoch"},
                    {**base, "label": "primary again"}]
    rows = []
    for cfg in configs:
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        row = run(cfg, device)
        rows.append(row)
        print(f'{row["label"]:>14}: {row["sps_median"]:>9,.0f} samples/s  (range {row["sps_min"]:,.0f} to '
              f'{row["sps_max"]:,.0f})  rollout {row["rollout_sps_median"]:,.0f}/s  update '
              f'{row["update_sps_median"]:,.0f} sample-epochs/s  rollout share {row["rollout_share"]:.0%}  '
              f'step {row["step_ms"]:.2f} ms  params {row["params"]:,}  peak {row["peak_gpu_mb"]:,.0f} MB', flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"torch": torch.__version__, "device": str(device),
                               "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                               "rows": rows}, indent=1), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
