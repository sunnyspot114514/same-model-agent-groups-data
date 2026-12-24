"""Reuse the original table logic with revised names/output location only."""
from pathlib import Path
import re
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.aamas2027_setup import export_paper_tables as original


if __name__=='__main__':
    original.PAPER=ROOT/'paper/aamas2027_v2'
    original.OUT=original.PAPER/'tables'
    original.OUT.mkdir(parents=True,exist_ok=True)
    original.NAMES.update(gemma='Gemma-4-31B-it',opus46='Claude Opus 4.6',opus55='Claude Opus 5.5')
    original.main()
    for p in original.OUT.glob('*.tex'):
        text=p.read_text(encoding='utf-8')
        text=re.sub(r'95\\% interval(?! / bound)',lambda m:r'95\% interval / bound',text)
        p.write_text(text,encoding='utf-8')
