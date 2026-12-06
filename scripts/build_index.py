"""Step 3 (rebuild only): embed every paper (title [SEP] abstract) with SPECTER2.

    python scripts/build_index.py          # about 10 minutes on an Apple M-series GPU
"""
import time

from papermentor import config
from papermentor.dataio.store import load_table, save_index
from papermentor.retrieval.encoder import Specter2Encoder

start = time.time()
papers = load_table("papers")
encoder = Specter2Encoder()
print(f"Encoding {len(papers)} papers on {encoder.device} ...")
vectors = encoder.encode_papers(papers["title"].tolist(), papers["abstract"].tolist())
out = save_index(papers["paper_id"].tolist(), vectors,
                 {"encoder": config.ENCODER_BASE, "adapter": config.PAPER_ADAPTER, "n_papers": len(papers)})
print(f"Saved {vectors.shape} to {out} in {time.time() - start:.0f}s")
