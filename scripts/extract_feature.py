import os, argparse, random, re, csv, pysam, subprocess, itertools, sys
import numpy as np
from collections import defaultdict
from multiprocessing import Pool

def get_args():
    parser = argparse.ArgumentParser(description="Feature Extractor")
    parser.add_argument('--eventalign', required=True)
    parser.add_argument('--bam', required=True)
    parser.add_argument('--reference', required=True)
    parser.add_argument('--ground_truth', help="Ground truth CSV")
    parser.add_argument('--feature_dir', required=True)
    parser.add_argument('--min_reads', type=int, default=10)
    parser.add_argument('--max_reads', type=int, default=500)
    parser.add_argument('--threads', type=int, default=64)
    parser.add_argument('--motif', default='NNCNN')
    return parser.parse_args()

def kmer_stats_factory():
    return {"sum": np.zeros(4), "sum_sq": np.zeros(4), "count": 0}

WORKER_BAM = None
WORKER_REF = None 
WORKER_GT = None
WORKER_LEN = None
WORKER_ARGS = None
WORKER_MOTIF = None
WORKER_RID = None
WORKER_SORTED_FILE = None

def init_worker(args, gt_map, tx_len, rid_map, sorted_file):
    global WORKER_BAM, WORKER_REF, WORKER_GT, WORKER_LEN, WORKER_ARGS, WORKER_MOTIF, WORKER_RID, WORKER_SORTED_FILE
    if not os.path.exists(args.bam + ".bai"):
        raise FileNotFoundError(f"BAM index (.bai) not found for {args.bam}")
    
    WORKER_BAM = pysam.AlignmentFile(args.bam, "rb")
    WORKER_REF = pysam.FastaFile(args.reference)
    WORKER_GT = gt_map
    WORKER_LEN = tx_len
    WORKER_ARGS = args
    WORKER_MOTIF = re.compile(args.motif.replace('N', '.'))
    WORKER_RID = rid_map
    WORKER_SORTED_FILE = sorted_file

def process_gene_chunk(tx_id, start_byte, end_byte):
    local_results = []
    local_accum = defaultdict(kmer_stats_factory)
    
    valid_range_start = 70
    valid_range_end = WORKER_LEN.get(tx_id, 0) - 84

    def process_target_pos(target_pos, window_dict):
        if target_pos < valid_range_start or target_pos > valid_range_end:
            return
        event_starts = range(target_pos - 4, target_pos + 1)
        
        center_event_start = target_pos - 2
        if center_event_start not in window_dict: return
        
        potential_r = list(window_dict[center_event_start].keys())
        
        if len(potential_r) < WORKER_ARGS.min_reads:
            return
            
        center_kmer = window_dict[center_event_start][potential_r[0]]['k']
        if not WORKER_MOTIF.match(center_kmer):
            return
            
        try:
            ref_window_9 = WORKER_REF.fetch(tx_id, target_pos-4, target_pos+5).upper()
        except KeyError:
            return
            
        if len(ref_window_9) != 9: return
        
        ref_window = ref_window_9[2:7] 
        win_kmers = [ref_window_9[i:i+5] for i in range(5)]

        bam_info = defaultdict(dict)
        valid_bam_reads = set()
        
        for read in WORKER_BAM.fetch(tx_id, max(0, target_pos-2), target_pos+3):
            if read.query_name not in potential_r:
                continue
            if read.query_sequence is None or read.query_qualities is None:
                continue
                
            pairs = read.get_aligned_pairs()
            ref_positions_in_aln = [r for q, r in pairs if r is not None]
            if not ref_positions_in_aln:
                continue
                
            min_r = min(ref_positions_in_aln)
            max_r = max(ref_positions_in_aln)
            
            if min_r > target_pos or max_r < target_pos:
                continue
                
            valid_bam_reads.add(read.query_name)
            p_dict = {r: q for q, r in pairs if r is not None and (target_pos-2) <= r <= (target_pos+2)}
            
            ins_dict = {}
            for idx in range(len(pairs)-1):
                q, r = pairs[idx]
                if r is not None and (target_pos-2) <= r <= (target_pos+2):
                    if pairs[idx+1][1] is None:
                        ins_dict[r] = 1.0

            qualities = read.query_qualities

            for i, base_pos in enumerate(range(target_pos-2, target_pos+3)):
                q_pos = p_dict.get(base_pos)
                bq = round(float(qualities[q_pos]) / 40.0, 5) if q_pos is not None else 0.0
                
                is_mis = 0.0
                if q_pos is not None and q_pos < len(read.query_sequence):
                    read_base = read.query_sequence[q_pos].upper()
                    if read_base != ref_window[i]:
                        is_mis = 1.0
                        
                is_del = 1.0 if q_pos is None else 0.0
                is_ins = ins_dict.get(base_pos, 0.0)
                
                bam_info[read.query_name][base_pos] = [bq, is_mis, is_ins, is_del]

        potential_r = [rn for rn in potential_r if rn in valid_bam_reads]
        
        if len(potential_r) < WORKER_ARGS.min_reads:
            return

        if len(potential_r) > WORKER_ARGS.max_reads:
            potential_r = random.sample(potential_r, WORKER_ARGS.max_reads)

        site_raw = []
        for rn in potential_r:
            row = []
            r_bam = bam_info.get(rn)
            center_ev = window_dict[center_event_start][rn]
            center_sig = np.fromstring(center_ev['samp'], sep=',') if center_ev['samp'] else np.array([])
            center_med = round(float(np.median(center_sig)), 5) if len(center_sig) > 0 else round(center_ev['m'], 5)
            
            for base_pos in range(target_pos - 2, target_pos + 3):
                es = base_pos - 2 
                ev_dict = window_dict.get(es, {})
                ev = ev_dict.get(rn)
                
                if ev is not None:
                    sig = np.fromstring(ev['samp'], sep=',') if ev['samp'] else np.array([])
                    med = round(float(np.median(sig)), 5) if len(sig) > 0 else round(ev['m'], 5)
                    row.extend([round(ev['m'], 5), round(ev['s'], 5), med, round(ev['d'], 5)])
                else:
                    row.extend([round(center_ev['m'], 5), round(center_ev['s'], 5), center_med, round(center_ev['d'], 5)])
                
                b_f = r_bam.get(base_pos)
                row.extend(b_f)
                
            row.append(int(WORKER_RID.get(rn, -1)))
            site_raw.append(row)
            
            mat = np.array(row[:-1]).reshape(5, 8)
            for i in range(5):
                km = win_kmers[i]
                local_accum[km]["sum"] += mat[i, :4]
                local_accum[km]["sum_sq"] += mat[i, :4]**2
                local_accum[km]["count"] += 1

        local_results.append({
            "tx": tx_id, "pos": target_pos, "label": 1 if target_pos in WORKER_GT[tx_id] else 0,
            "cov": len(potential_r), "kms": "|".join(win_kmers), "feats": site_raw
        })

    with open(WORKER_SORTED_FILE, 'rb') as f:
        f.seek(start_byte)
        window_dict = {}
        current_pos = -1
        processed_pos = set()
        
        while f.tell() < end_byte:
            line = f.readline()
            if not line: break
            
            try:
                line_str = line.decode('ascii').strip()
                cols = line_str.split('\t')
                if len(cols) < 7: continue
                
                p = int(cols[1])
                rn = cols[3]
                if p not in window_dict: window_dict[p] = {}
                
                window_dict[p][rn] = {
                    'm': float(cols[4]), 's': float(cols[5]), 'd': float(cols[6]),
                    'k': cols[2], 'samp': cols[7] if len(cols) > 7 else ""
                }
                
                if p > current_pos:
                    if current_pos != -1:
                        for es in list(window_dict.keys()):
                            target_pos = es + 2
                            if target_pos <= p - 2 and target_pos not in processed_pos:
                                process_target_pos(target_pos, window_dict)
                                processed_pos.add(target_pos)
                        for d_pos in list(window_dict.keys()):
                            if d_pos < p - 6:
                                del window_dict[d_pos]
                    current_pos = p
            except Exception:
                continue
                
        for es in list(window_dict.keys()):
            target_pos = es + 2
            if target_pos not in processed_pos:
                process_target_pos(target_pos, window_dict)
                processed_pos.add(target_pos)
            
    return local_results, local_accum

def main():
    args = get_args()
    if not os.path.exists(args.feature_dir): os.makedirs(args.feature_dir)

    print(">>> Step 1: Loading reference and ground truth...")
    tx_len = {}
    with open(args.reference, 'r') as f:
        curr_id, seq_len = None, 0
        for line in f:
            if line.startswith(">"):
                if curr_id: tx_len[curr_id] = seq_len
                curr_id = line[1:].split()[0].strip()
                seq_len = 0
            else:
                seq_len += len(line.strip())
        if curr_id: tx_len[curr_id] = seq_len

    gt_map = defaultdict(set)
    if args.ground_truth:
        with open(args.ground_truth, 'r') as f:
            for r in csv.reader(f):
                if r and not r[0].startswith('#'):
                    gt_map[r[0].strip()].add(int(r[1]) + 69)

    print(">>> Step 2: High-Performance Parallel Sorting...")
    sorted_file = os.path.join(args.feature_dir, "sorted_ev.tmp")
    cmd = (
        f"export LC_ALL=C && "
        f"tail -n +2 {args.eventalign} | "
        f"cut -f1,2,3,4,7,8,9,16 | "
        f"sort -t$'\\t' -k1,1 -k2,2n --parallel={args.threads} -S 10G > {sorted_file}"
    )
    subprocess.run(cmd, shell=True, check=True)

    print(">>> Step 3: Fast Scan for Read ID Mapping and Indexes...")
    rid_map = {}
    tx_offsets = {}
    
    with open(sorted_file, 'rb') as f:
        curr_tx = None
        start_offset = 0
        while True:
            prev_offset = f.tell()
            line = f.readline()
            if not line:
                if curr_tx: tx_offsets[curr_tx] = (start_offset, prev_offset)
                break
                
            try:
                tab1 = line.find(b'\t')
                tx_id = line[:tab1].decode('ascii')
                
                tab2 = line.find(b'\t', tab1 + 1)
                tab3 = line.find(b'\t', tab2 + 1)
                tab4 = line.find(b'\t', tab3 + 1)
                rn = line[tab3+1:tab4].decode('ascii')
                
                if tx_id != curr_tx:
                    if curr_tx:
                        tx_offsets[curr_tx] = (start_offset, prev_offset)
                    curr_tx = tx_id
                    start_offset = prev_offset
                    
                if rn not in rid_map:
                    rid_map[rn] = len(rid_map)
            except Exception:
                continue

    print(f">>> Found {len(tx_offsets)} Transcripts.")
    print(">>> Step 4: Multi-process True Streaming Extraction...")
    global_accum = defaultdict(kmer_stats_factory)
    
    with open(os.path.join(args.feature_dir, "data.csv"), 'w') as f_out, \
         open(os.path.join(args.feature_dir, "index.csv"), 'w') as f_idx, \
         Pool(processes=args.threads, initializer=init_worker, initargs=(args, gt_map, tx_len, rid_map, sorted_file)) as pool:
        
        writer = csv.writer(f_out)
        idx_writer = csv.writer(f_idx)
        
        writer.writerow(["ref", "position", "label", "coverage", "window_kmers", "features"])
        idx_writer.writerow(["transcript_id", "transcript_position", "gound_truth_ratio", "start", "end", "n_reads"])
        
        def job_generator():
            for tx, (s_b, e_b) in tx_offsets.items():
                yield tx, s_b, e_b

        for res_list, accum_dict in pool.starmap(process_gene_chunk, job_generator()):
            for km, stats in accum_dict.items():
                global_accum[km]["sum"] += stats["sum"]
                global_accum[km]["sum_sq"] += stats["sum_sq"]
                global_accum[km]["count"] += stats["count"]
                
            for s in res_list:
                start_byte = f_out.tell()
                row = [s["tx"], s["pos"], s["label"], s["cov"], s["kms"], s["feats"]]
                
                writer.writerow(row)
                f_out.flush()
                end_byte = f_out.tell()
                
                idx_writer.writerow([s["tx"], s["pos"], s["label"], start_byte, end_byte, s["cov"]])
                f_idx.flush()

    if os.path.exists(sorted_file): os.remove(sorted_file)
    
    print(">>> Finalizing auxiliary files...")
    with open(os.path.join(args.feature_dir, "norm_factors.csv"), 'w') as f:
        w = csv.writer(f); w.writerow(["motif", "signal_mean", "signal_std"])
        for km, st in global_accum.items():
            n = st["count"]
            if n == 0: continue
            mu = [round(x, 5) for x in (st["sum"] / n).tolist()]
            sigma = [round(x, 5) for x in np.sqrt(np.maximum((st["sum_sq"] / n) - np.array(mu)**2, 1e-8)).tolist()]
            w.writerow([km, mu, sigma])

    with open(os.path.join(args.feature_dir, "read_id.csv"), 'w') as f:
        w = csv.writer(f); w.writerow(["index", "read_id"])
        for rn, idx in sorted(rid_map.items(), key=lambda x: x[1]): w.writerow([idx, rn])

if __name__ == "__main__": main()

