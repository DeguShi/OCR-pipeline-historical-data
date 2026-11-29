"""E22 Colab launcher, run on the VM with `colab exec -s e22 -f records/colab_jobs/e22_launch.py`. Before it, upload
/content/code.tgz (`git archive HEAD`), /content/e22_sha.txt and /content/e22_job.txt holding "MODE PART..." (MODE
smoke | full; PARTs of tools/run_e22.sh, run in the given order). A part whose OUT/done_PART exists is skipped, so a
relaunch resumes at the next part. Idempotent: never relaunches a running job. MODE smoke / full (Spanish) or
smoke_fr / full_fr (French). Smoke = every recognizer and dictionary on pseudo-page 1 of dev (and of train for
Spanish); the dictionaries it builds are reused by the full run. smoke_gm / full_gm: GERMANA (stage A2) with the Spanish
dictionaries (smoke = sample page 10, source page Im0100); needs /content/germana_dl/germana.tar.gz. An optional /content/e22_stage.txt ("NAME DICTS...")
restricts the dictionaries, e.g. "pt pt" while the Spanish one cannot be built yet; markers become done_PART_NAME."""
import subprocess
import tarfile
from pathlib import Path

MODE, *PARTS = Path('/content/e22_job.txt').read_text().split()
W = Path('/content/e22')
LOG = W / f'outputs/job_{MODE}.log'
if LOG.exists() and 'JOB_' not in LOG.read_text(errors='replace'):
    print(f'e22 {MODE} already running, not relaunched')
    raise SystemExit(0)
if LOG.exists() and 'JOB_FAILED' in LOG.read_text(errors='replace'):  # failures keep their logs
    LOG.rename(LOG.with_name(f'job_failed_{MODE}_{int(LOG.stat().st_mtime)}.log'))
W.mkdir(exist_ok=True)
tarfile.open('/content/code.tgz').extractall(W, filter='data')  # the uploaded commit, over any older one
SHA = Path('/content/e22_sha.txt').read_text().strip()
JOB = r'''#!/bin/bash
set -euo pipefail
cd /content/e22
SECONDS=0
if [ ! -f /content/setup_done ]; then
  (command -v /usr/bin/time >/dev/null || (apt-get -qq update && apt-get -qq install -y time)) >/dev/null 2>&1
  env -u PYTHONPATH -u UV_SYSTEM_PYTHON bash -c '(command -v uv || pip install -q uv) >/dev/null && uv venv -q --python 3.12.12 --python-preference only-managed /content/venv && uv pip install -q --python /content/venv/bin/python -r requirements.txt -r tools/requirements-e22.txt'
  touch /content/setup_done
fi
echo "PART setup ${SECONDS}s"
export PY=/content/venv/bin/python
DEV=cpu; nvidia-smi >/dev/null 2>&1 && DEV=cuda:0
N=$(nproc); export E22_JOBS=$(( N > 1 ? N : 1 ))
case MODE_HERE in
  smoke) O=outputs/e22_smoke; export E22_SPLITS="dev train" E22_PAGES=1 ;;
  full) O=outputs/e22 ;;
  smoke_fr) O=outputs/e22fr_smoke; export E22_LANG=fr E22_SPLITS=dev E22_PAGES=1 ;;
  full_fr) O=outputs/e22fr; export E22_LANG=fr ;;
  smoke_gm) O=outputs/e22gm_smoke; export E22_SET=germana E22_GERMANA=/content/germana_dl/germana.tar.gz E22_PAGES=10 ;;  # pseudo-page 10 = source page Im0100 (pages are numbered by position in the sample)
  full_gm) O=outputs/e22gm; export E22_SET=germana E22_GERMANA=/content/germana_dl/germana.tar.gz ;;
esac
# optional stage: /content/e22_stage.txt = "NAME DICTS..." restricts the dictionaries; done markers carry NAME
STAGE=; if [ -s /content/e22_stage.txt ]; then read -r STAGE DICTS_STAGE < /content/e22_stage.txt; export E22_DICTS="$DICTS_STAGE"; fi
MARK=${STAGE:+_$STAGE}
# optional /content/e22_env.sh: plain `export NAME=value` lines (e.g. E22_DUMP_REVISION), copied into the output dir
if [ -f /content/e22_env.sh ]; then . /content/e22_env.sh; mkdir -p $O; cp /content/e22_env.sh $O/env$MARK.sh; fi
mkdir -p $O; echo SHA_HERE > $O/git_sha.txt
sha256sum tools/run_e22.sh tools/e22_prepare_catmus.py tools/export_line_posteriors.py tools/e22_report.py \
  tools/build_period_lexicon.py tools/postcorr_from_posteriors.py tools/score_lines.py tools/block_bootstrap.py \
  tools/fill_gutenberg_cache.py tools/e22_prepare_germana.py records/colab_jobs/e22_launch.py \
  configs/e22/*.json > $O/sha_tools.txt
(echo "device $DEV jobs $E22_JOBS"; uv pip freeze -p /content/venv/bin/python; nvidia-smi; nproc; free -g; hostname) > $O/machine.txt 2>&1 || true
for part in PARTS_HERE; do
  [ -f $O/done_$part$MARK ] && { echo "SKIP $part$MARK (done)"; continue; }
  SECONDS=0; /usr/bin/time -v bash tools/run_e22.sh $part $O $DEV 2> $O/time_$part$MARK.txt || { echo "PART $part$MARK FAILED"; tail -30 $O/time_$part$MARK.txt; exit 1; }
  echo "PART $part$MARK ${SECONDS}s (dictionaries: ${E22_DICTS:-all})"
  grep -E 'Elapsed|Maximum resident' $O/time_$part$MARK.txt | sed "s/^/  $part /"
  touch $O/done_$part$MARK
done
'''.replace('MODE_HERE', MODE).replace('PARTS_HERE', ' '.join(PARTS)).replace('SHA_HERE', SHA)
open(f'/content/e22_{MODE}.sh', 'w').write(JOB)
(W / 'outputs').mkdir(exist_ok=True)
subprocess.Popen(['bash', '-c', f'(bash /content/e22_{MODE}.sh && echo JOB_OK || echo JOB_FAILED) > {LOG} 2>&1'],
                 start_new_session=True, cwd=str(W))
print(f'e22 {MODE} {PARTS} job started')
