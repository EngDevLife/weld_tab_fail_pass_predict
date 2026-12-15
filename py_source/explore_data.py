from pathlib import Path
import re

import pandas as pd
from PIL import Image, ImageDraw2

ROOT = Path(__file__).resolve().parents[1] # 두 단계(1) 위 상위 폴더
DATA = ROOT.parent / "data" # path 라이브러리 활용 /로 경로 합치기 가능

RAW = DATA / "raw"
MANIFEST = ROOT / "py_source" / "rule_based" / "crop_manifest.csv"
BOX_DIR = DATA / "review" / "boxes"
SPLIT = ROOT / "labels" / "split.csv"
INNER = (13 / 99, 22 / 151, 77 / 99, 138 / 151) # 틀 안에 탭 본체의 비율 -> 틀은 여백을 포함해서 구성하고, 대표적인 탭의 크기가 해당 크기로 구성 됨. (x0, y0 좌상단 -> x1, y1)



def part1_numbers(m) :
    
    pass

def part2_times() :

    photos = None
    return photos

def part3_boxes(m) :
    pass

def part4_split(photos) :
    pass

if __name__ == "__main__" :
    m = pd.read_csv(MANIFEST)
    part1_numbers(m)
    photos = part2_times()
    part3_boxes(m)
    part4_split(photos)
