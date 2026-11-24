"""Setup (free-tier Colab or local); run from the repository root.

  python setup_pipeline.py                          # installs Kraken + text deps (never torch), fetches and checks
                                                    # the files configs/final_v6.json needs
  python setup_pipeline.py --config configs/final_v5.json
  python setup_pipeline.py --skip-install           # only fetches and checks the files

The lexicon and context LM of the final configuration ship with the repository. The fine-tuned recognizers are
hosted on the Hugging Face Hub and the public base models on Zenodo; every download is hash-checked.
"""
import argparse
import hashlib
import json
import logging
import subprocess
import sys
import urllib.request
from pathlib import Path

logger = logging.getLogger(__name__)
KRAKEN = 'kraken @ git+https://github.com/mittagessen/kraken.git@bb487219e7d8289274443d1ad0989efb4924dc2a'
PACKAGES = [KRAKEN, 'transformers==4.57.1', 'rapidfuzz==3.14.1']
CONFIG = Path('configs/final_v6.json')
HUB = 'https://huggingface.co/KobayashiShiroe/OCR-pipeline-historical-data/resolve/main'
RESOURCE_KEYS = ('lexicon', 'period_lexicon', 'context_lm', 'edit_costs')
DOWNLOADS = {  # path (as engine.MODELS / configs expect) -> (url, algorithm, digest)
    Path('models/finetuned/st_c1m.safetensors'):  # final recognizer (v6)
        (f'{HUB}/st_c1m.safetensors', 'sha256', '8b1488d66916357ab9ad1770e5e53777573295f5d2bbc987fb25c717a75ad15a'),
    Path('models/finetuned/st_g3m.safetensors'):  # v5 recognizer
        (f'{HUB}/st_g3m.safetensors', 'sha256', 'd41ac347a293d5d7a3588a7a0b771aa7a9332f3a540b13f7ded18f11fd1eee4d'),
    Path('models/10.5281_zenodo.21788410/medium.safetensors'):
        ('https://zenodo.org/records/21788410/files/medium.safetensors?download=1', 'md5',
         'e3411a453ce3b9e9efae3f8631d85762'),
    Path('models/10.5281_zenodo.14543904/traprinq.mlmodel'):  # E20 external recognizer
        ('https://zenodo.org/records/14543904/files/traprinq.mlmodel?download=1', 'md5',
         'b7f84ede75a0665c275346d94fdc1b95'),
    Path('models/10.5281_zenodo.13788177/mccatmus.mlmodel'):  # E20 external recognizer (McCATMuS_nfd_nofix_V1)
        ('https://zenodo.org/api/records/13788177/files/McCATMuS_nfd_nofix_V1.mlmodel/content', 'md5',
         'e531463f631303c700750784b4f9ed63'),
    Path('models/finetuned/e20/r4_traprinq_lr3e-4.safetensors'):  # E20 R4 (records/e20/train/selection.json)
        (f'{HUB}/e20/r4_traprinq_lr3e-4.safetensors', 'sha256',
         'a891fef0450f34238eac6b726c9ca55d0ac2b8840d5dccce594c7748d976e92e'),
    Path('models/finetuned/e20/r5_mccatmus_lr3e-4.safetensors'):  # E20 R5
        (f'{HUB}/e20/r5_mccatmus_lr3e-4.safetensors', 'sha256',
         '97254bd758fce9d09c0c919ec75ceb78feb484e18791d6b5106899a769d34dec'),
    Path('models/finetuned/x04/x04_raw.safetensors'):  # X04 control (records/x04)
        (f'{HUB}/x04/x04_raw.safetensors', 'sha256',
         'aec2d06e897cdd8716d8fea1ccb87c69af4ec891d2d84d37b4e83505b4040862'),
    Path('models/finetuned/x04/x04_blue_illum.safetensors'):  # X04 channel b + illumination
        (f'{HUB}/x04/x04_blue_illum.safetensors', 'sha256',
         'b031c2a86b5710844896e584123218e863a176b2a3054f3adf1f704becd0704a'),
    Path('models/finetuned/x04/x04_illum.safetensors'):  # X04 illumination (frozen variant)
        (f'{HUB}/x04/x04_illum.safetensors', 'sha256',
         '17da5634553e63805f12908ac42568517bddbca0b0656dc1ce4c4d1b43628250'),
    Path('models/lexicon/pt_br_50k.txt'):
        ('https://raw.githubusercontent.com/hermitdave/FrequencyWords/master/content/2018/pt_br/pt_br_50k.txt',
         'sha256', 'a61d6f2ede97c5daad5fb3907b72a228f0aff12668be6d24da590d20804fa611'),
}


def digest(path: Path, algorithm: str) -> str:
    return hashlib.new(algorithm, path.read_bytes(), usedforsecurity=False).hexdigest()


def fetch(path: Path, url: str, algorithm: str, expected: str) -> None:
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        logger.info('downloading %s', path)
        urllib.request.urlretrieve(url, path)
    actual = digest(path, algorithm)
    if actual != expected:
        raise ValueError(f'{path}: {algorithm} {actual} != {expected}; delete it and rerun')
    logger.info('ok %s', path)


def needed(config: Path) -> list[Path]:
    """Recognizer weights and lexicon/LM files the configuration names."""
    from ocr_pipeline.engine import MODELS

    data = json.loads(config.read_text(encoding='utf-8'))
    return [MODELS[data['rec']['model']], *(Path(data['post'][k]) for k in RESOURCE_KEYS if data['post'].get(k))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, default=CONFIG)
    parser.add_argument('--skip-install', action='store_true')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
    if not Path('ocr_pipeline/run.py').is_file():
        raise SystemExit('run from the repository root')
    if not args.skip_install:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *PACKAGES], check=True)
    for path in needed(args.config):
        if path in DOWNLOADS:
            fetch(path, *DOWNLOADS[path])
        elif path.is_file():
            logger.info('ok %s', path)
        else:
            raise SystemExit(f'{path} is missing: rebuild it with tools/build_period_lexicon.py (see records/README.md)')


if __name__ == '__main__':
    main()
