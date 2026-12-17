#!/bin/bash
# 제출용 ZIP 만들기. 사용: bash tools_pack.sh <대표학번> <대표영문이름>   예: bash tools_pack.sh 202533319 Kim_JaeSeon
set -e
cd "$(dirname "$0")"
SID="${1:?학번}"; NAME="${2:?영문이름}"; OUT="Final_${SID}_${NAME}"
rm -rf "/tmp/$OUT" && mkdir -p "/tmp/$OUT/1_Document" "/tmp/$OUT/2_Code" "/tmp/$OUT/3_Demo"
cp docs/project_doc.pdf "/tmp/$OUT/1_Document/"
rsync -a --exclude 'data/raw' --exclude 'data/processed' --exclude '__pycache__' --exclude '.venv' --exclude 'orag' --exclude 'backup' --exclude '.env' --exclude '.en' --exclude 'Final_*.zip' --exclude '*.pid' --exclude '*.log' --exclude 'docs/*.pdf' --exclude 'tools_pack.sh' ./ "/tmp/$OUT/2_Code/"
[ -f docs/demo_link.txt ] && cp docs/demo_link.txt "/tmp/$OUT/3_Demo/" || echo "데모 영상 링크를 여기에 적으세요" > "/tmp/$OUT/3_Demo/demo_link.txt"
(cd /tmp && rm -f "$OUT.zip" && zip -qr "$OUT.zip" "$OUT") && mv "/tmp/$OUT.zip" ./ && ls -lh "$OUT.zip" && unzip -l "$OUT.zip" | tail -3
