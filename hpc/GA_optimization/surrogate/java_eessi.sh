#!/bin/bash
set -e
if [[ -n "${SURROGATE_JAVA_ENV:-}" ]]; then
    # NUL-delimited entries preserve spaces and multiline environment values.
    mapfile -d '' -t java_env < "$SURROGATE_JAVA_ENV"
    exec /usr/bin/env -i "${java_env[@]}" java "$@"
fi
# Retain standalone/manual usage outside the optimisation job.
exec /bin/bash -l -c 'set -e; module purge; module load EESSI/2026.06; module load Java/25.36; exec java "$@"' java "$@"
