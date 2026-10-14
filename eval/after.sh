#!/bin/bash
# after.sh <lane> <steps...>: wait until the current run_all.sh of that lane exits, then run the steps.
lane=$1
while pgrep -f "bash run_all.sh $lane " > /dev/null; do sleep 60; done
exec bash "$(dirname "$0")/run_all.sh" "$@"
