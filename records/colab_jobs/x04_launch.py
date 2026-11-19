"""X04 Colab launcher, run on the VM with `colab exec -s x04 -f records/colab_jobs/x04_launch.py`. Before it, upload
/content/code.tgz (`git archive HEAD`), /content/x04_sha.txt and /content/x04_job.txt holding
"MODE PRECISION VARIANT..." (MODE smoke | full; PRECISION 16-mixed on a T4, bf16-mixed on an L4 as st_c1m; VARIANT
raw | blue_illum | illum, trained one after another in this order). A variant whose OUT/VARIANT/done exists is
skipped, so a relaunch resumes at the next variant. Idempotent: never relaunches a running job."""
import subprocess
import tarfile
from pathlib import Path

MODE, PRECISION, *VARIANTS = Path('/content/x04_job.txt').read_text().split()
W = Path('/content/x04')
LOG = W / f'outputs/job_{MODE}.log'
if LOG.exists() and 'JOB_' not in LOG.read_text(errors='replace'):
    print(f'x04 {MODE} already running, not relaunched')
    raise SystemExit(0)
if not (W / 'tools/run_x04.sh').exists():
    W.mkdir(exist_ok=True)
    tarfile.open('/content/code.tgz').extractall(W, filter='data')
SHA = Path('/content/x04_sha.txt').read_text().strip()
JOB = r'''#!/bin/bash
set -euo pipefail
cd /content/x04
SECONDS=0
if [ ! -f /content/setup_done ]; then
  (command -v /usr/bin/time >/dev/null || (apt-get -qq update && apt-get -qq install -y time)) >/dev/null 2>&1
  env -u PYTHONPATH -u UV_SYSTEM_PYTHON bash -c '(command -v uv || pip install -q uv) >/dev/null && uv venv -q --python 3.12.12 --python-preference only-managed /content/venv && uv pip install -q --python /content/venv/bin/python -r requirements.txt'
  touch /content/setup_done
fi
if [ ! -f /content/train_setup_done ]; then  # the 2026-11-19 smoke died here: ketos' tensorboard logger needs it
  env -u PYTHONPATH -u UV_SYSTEM_PYTHON uv pip install -q --python /content/venv/bin/python -r tools/requirements-train.txt
  touch /content/train_setup_done
fi
echo "PART setup ${SECONDS}s"
N=$(nproc)
export PY=/content/venv/bin/python KETOS=/content/venv/bin/ketos E20_PRECISION=PREC_HERE
export E20_TRAIN_WORKERS=$(( N > 8 ? 8 : N )) E20_THREADS=$(( N > 12 ? 12 : N ))
if [ MODE_HERE = smoke ]; then
  O=outputs/x04_smoke; rm -rf $O; export E20_EPOCHS=1 X04_TUNE=6 X04_SWEEP=0
else
  O=outputs/x04
fi
for V in VARS_HERE; do
  [ -f $O/$V/done ] && { echo "SKIP $V (done)"; continue; }
  mkdir -p $O/$V; echo SHA_HERE > $O/$V/git_sha.txt
  sha256sum tools/run_x04.sh tools/run_e20.sh tools/rebuild_training_lines.py configs/x04/$V.json tools/export_posteriors.py tools/postcorr_from_posteriors.py tools/p6_sweep.py tools/score_lines.py > $O/$V/sha_tools.txt
  (echo "precision $E20_PRECISION workers $E20_TRAIN_WORKERS threads $E20_THREADS"; uv pip freeze -p /content/venv/bin/python > $O/$V/env.txt; nvidia-smi; nproc; free -g; hostname) > $O/$V/machine.txt 2>&1 || true
  for part in train tune; do
    SECONDS=0; /usr/bin/time -v bash tools/run_x04.sh $part $V $O cuda:0 2> $O/$V/time_$part.txt; echo "PART $V $part ${SECONDS}s"
    grep -E 'Elapsed|Maximum resident' $O/$V/time_$part.txt | sed "s/^/  $V $part /"
  done
  touch $O/$V/done
done
'''.replace('MODE_HERE', MODE).replace('PREC_HERE', PRECISION).replace('VARS_HERE', ' '.join(VARIANTS)).replace('SHA_HERE', SHA)
open(f'/content/x04_{MODE}.sh', 'w').write(JOB)
(W / 'outputs').mkdir(exist_ok=True)
subprocess.Popen(['bash', '-c', f'(bash /content/x04_{MODE}.sh && echo JOB_OK || echo JOB_FAILED) > {LOG} 2>&1'],
                 start_new_session=True, cwd=str(W))
print(f'x04 {MODE} {PRECISION} {VARIANTS} job started')
