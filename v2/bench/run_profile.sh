# Every part of benchmark P0 for one profile, one after another, the settings of the pilots included.
# From the repository root in Git Bash, on a machine that nobody else uses for the overnight profile:
#
#     bash v2/bench/run_profile.sh overnight --confirm-long-run
#
# The training parts refuse to start without --confirm-long-run, which only the owner approves.
# The start books come from v2/studies/f0_pilots/build_books.py. Text goes to runs/v2/f0_b1, records to v2/bench/out.
source v2/env.sh
PROFILE=${1:?everyday or overnight}
CONFIRM=${2:-}
LOGS=runs/v2/f0_b1
BOOKS=runs/v2/f0_pilots/books
PILOT="--no-soak --controller-share 1 --controllers STILL --widths 128 --train-games 256 1024"
mkdir -p $LOGS
failed=0
part() {
    name=$1
    shift
    echo "$(date +%H:%M:%S) $PROFILE $name"
    "$LANESIM_PY" v2/bench/f0_bench.py "$@" --profile $PROFILE > $LOGS/${PROFILE}_$name.txt 2>&1 || { echo "  FAILED, see $LOGS/${PROFILE}_$name.txt"; failed=1; }
}
part interface interface
part env env
part inference inference
part p1a train $PILOT --start-book $BOOKS/p1a_two_training.book --episode-ticks 150 $CONFIRM
part p1b train $PILOT --start-book $BOOKS/p1b_training.book --episode-ticks 1200 $CONFIRM
part p1c train $PILOT $CONFIRM
part sweep_and_soak train $CONFIRM
exit $failed
