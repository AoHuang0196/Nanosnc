#!/bin/bash
GT_FILE="bench/ground_truth_site/m5C_gt_rate.csv"
EVENT_FILE="bench/1_preprocessing/Mus_rep2/event/event_rep2.txt"

echo "Searching for a POSITIVE site..."

grep -v "^#" $GT_FILE | while separator=',' read -r ref pos rate; do
    # 转换坐标
    target_pos=$((pos + 69))
    
    # 快速检查 event 中是否存在该位点且覆盖度足够
    count=$(grep -w "$ref" $EVENT_FILE | awk -v p=$target_pos '$2==p' | head -n 20 | wc -l)
    
    if [ "$count" -ge 10 ]; then
        # 检查基序 (取第3列 kmer)
        kmer=$(grep -w "$ref" $EVENT_FILE | awk -v p=$target_pos '$2==p' | head -n 1 | cut -f 3)
        if [[ $kmer =~ ..C[C] ]]; then
            echo "MATCH FOUND!"
            echo "Transcript: $ref"
            echo "GT_Pos: $pos -> Event_Pos: $target_pos"
            echo "Kmer: $kmer"
            echo "Coverage: $count"
            break
        fi
    fi
done