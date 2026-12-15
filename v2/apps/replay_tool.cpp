// Records and checks replay files from the command line. The cross-build checks use it: a
// replay recorded by one build must verify in every other build.
//
//   lanesim_replay record <ruleset.toml> <out.lsreplay> <ticks>   record the scripted scene
//   lanesim_replay verify <in.lsreplay>                           play it back and check the digests
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

#include "replay.hpp"
#include "scene.hpp"

namespace {

// Binary mode on purpose: text mode on Windows would rewrite line endings inside the file.
std::string read_file(const char* path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        std::fprintf(stderr, "cannot open %s\n", path);
        std::exit(EXIT_FAILURE);
    }
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

int record(const char* ruleset_path, const char* out_path, int ticks) {
    std::string error;
    auto recorder = lanesim::Recorder::start(read_file(ruleset_path), 30, error);
    if (!recorder) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return EXIT_FAILURE;
    }
    support::Rng rng(20261214);
    for (int t = 0; t < ticks; ++t) {
        recorder->step(support::scene_commands(rng, recorder->game().state()));
    }
    const lanesim::Replay replay = recorder->replay();
    const std::vector<std::byte> bytes = lanesim::encode_replay(replay);
    std::ofstream out(out_path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    std::printf("recorded %u ticks, %zu commands, final digest %s\n", replay.tick_count, replay.commands.size(),
                lanesim::to_hex(replay.final_digest).c_str());
    return out ? EXIT_SUCCESS : EXIT_FAILURE;
}

int verify(const char* path) {
    const std::string file = read_file(path);
    std::string error;
    auto replay = lanesim::decode_replay(std::as_bytes(std::span(file)), error);
    if (!replay) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return EXIT_FAILURE;
    }
    auto player = lanesim::Player::open(*replay, error);
    if (!player) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return EXIT_FAILURE;
    }
    if (player->run_to_end() != lanesim::PlaybackStatus::Finished) {
        std::fprintf(stderr, "DIVERGED at tick %u\n", player->game().state().tick);
        return EXIT_FAILURE;
    }
    std::printf("verified %u ticks, %zu commands, final digest %s\n", replay->tick_count, replay->commands.size(),
                lanesim::to_hex(replay->final_digest).c_str());
    return EXIT_SUCCESS;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string_view mode = argc > 1 ? argv[1] : "";
    if (mode == "record" && argc == 5) {
        const std::string_view text = argv[4];
        int ticks = 0;
        const auto parsed = std::from_chars(text.data(), text.data() + text.size(), ticks);
        if (parsed.ec == std::errc() && parsed.ptr == text.data() + text.size() && ticks >= 0) {
            return record(argv[2], argv[3], ticks);
        }
    }
    if (mode == "verify" && argc == 3) {
        return verify(argv[2]);
    }
    std::fprintf(stderr, "usage: lanesim_replay record <ruleset.toml> <out.lsreplay> <ticks>\n"
                         "       lanesim_replay verify <in.lsreplay>\n");
    return EXIT_FAILURE;
}
