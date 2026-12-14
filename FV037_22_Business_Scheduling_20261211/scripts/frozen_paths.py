from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
FROZEN=ROOT/'frozen_TR037'
for p in reversed((FROZEN/'scripts',FROZEN/'reference/scripts',FROZEN/'reference',FROZEN/'official_mappo')):
    sys.path.insert(0,str(p))
