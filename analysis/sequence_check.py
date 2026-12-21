"""Diagnostic of between-fold sequence similarity, never used to form groups.
If provided, --metadata verifies the original ATLAS table and regenerates the
32-chain subset. All scores and the subset are supplied for offline use.
"""
from pathlib import Path
import argparse, csv, hashlib, itertools
from Bio import Align
from Bio.Align import substitution_matrices
import numpy as np
ROOT=Path(__file__).resolve().parent

def read(f,delimiter=','):
    with open(f,encoding='utf-8',newline='') as fh:return list(csv.DictReader(fh,delimiter=delimiter))

def write(f,rows):
    with open(f,'w',newline='') as fh:
        w=csv.DictWriter(fh,list(rows[0]));w.writeheader();w.writerows(rows)

p=argparse.ArgumentParser(); p.add_argument('--metadata',type=Path);args=p.parse_args()
groups={r['id']:r for r in read(ROOT/'legacy/split.csv')}; subset=ROOT/'atlas_panel_sequences.csv'
if args.metadata:
    assert hashlib.sha256(args.metadata.read_bytes()).hexdigest()=='844c52cbc829fb3a47bf91ecaa4209cc00be689c7ea401c814091ca68fb6ebe6'
    raw={r['PDB']:r for r in read(args.metadata,'\t')}
    assert all(raw[k]['UniProt']==groups[k]['UniProt'] for k in groups)
    write(subset,[dict(id=k,sequence=raw[k]['sequence']) for k in sorted(groups)])
seq={r['id']:r['sequence'] for r in read(subset)}
assert seq.keys()==groups.keys() and all(len(seq[k])==int(groups[k]['length']) for k in seq)
missing={k for k in groups if groups[k]['CATH_topology']=='-'}; assert len(missing)==4
aligner=Align.PairwiseAligner(mode='global'); aligner.substitution_matrix=substitution_matrices.load('BLOSUM62')
aligner.open_gap_score=-11;aligner.extend_gap_score=-1
rows=[]
for a,b in itertools.combinations(sorted(groups),2):
    if groups[a]['fold']==groups[b]['fold']:continue
    aln=aligner.align(seq[a],seq[b])[0]; i,j=aln.indices
    ok=(i>=0)&(j>=0); n=int(ok.sum()); identity=sum(seq[a][u]==seq[b][v] for u,v in zip(i[ok],j[ok]))
    assert aln.counts().identities==identity
    rows.append(dict(a=a,b=b,group_a=groups[a]['fold'],group_b=groups[b]['fold'],missing_cath=int(a in missing or b in missing),
        score=aln.score,columns=len(i),paired=n,identities=identity,identity_pct=100*identity/len(i),
        nongap_identity_pct=100*identity/n,coverage_min_pct=100*n/max(len(seq[a]),len(seq[b]))))
assert len(rows)==384
write(ROOT/'tables/sequence_pairs.csv',rows)
for rs in [rows,[r for r in rows if r['missing_cath']]]:
    print(len(rs),'cross-group pairs; maximum global identity:',max(rs,key=lambda r:r['identity_pct']))
    print('>=80% coverage on both:',len([r for r in rs if r['coverage_min_pct']>=80]),'max identity excluding gaps:',max((r['nongap_identity_pct'] for r in rs if r['coverage_min_pct']>=80),default=None))
