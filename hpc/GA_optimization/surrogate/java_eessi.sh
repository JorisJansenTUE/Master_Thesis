#!/bin/bash -l
set -e
module purge
module load EESSI/2026.06
module load Java/25.36
exec java "$@"
