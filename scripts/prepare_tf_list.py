"""Build the TF list used to split the RNA into RNA-WO-TF and TF.

Source: Lambert et al. (2018), "The Human Transcription Factors", Cell
172(4):650-665 (humantfs.ccbr.utoronto.ca, v1.01): 1,639 curated human
TFs. The list is downloaded once and cached; its names are matched to the
gene symbols of the raw RNA h5ad, and the matched TFs are written one per
line, ready for ``scripts/prepare_dataset.py --tf``.

Usage:
    pixi run --frozen python scripts/prepare_tf_list.py \\
        --rna sample_data/Glue/10x-multiome/10x-Multiome-Pbmc10k-RNA.h5ad \\
        --outdir sample_data/Glue/tf_lists

    pixi run --frozen python scripts/prepare_dataset.py \\
        --rna sample_data/Glue/10x-multiome/10x-Multiome-Pbmc10k-RNA.h5ad \\
        --atac sample_data/Glue/10x-multiome/10x-Multiome-Pbmc10k-ATAC.h5ad \\
        --tf sample_data/Glue/tf_lists/lambert2018_tfs_in_10x-Multiome-Pbmc10k-RNA.txt

Mouse (SNARE-seq, SHARE-seq): ``--source scenic_mm`` uses the pySCENIC
mouse TF list (``allTFs_mm.txt``, 1,860 TFs) instead.
"""

import argparse
import os
import urllib.request
from typing import List, Optional, Sequence, Tuple

import anndata as ad
import numpy as np
import scipy.sparse as sp


class TFList:
    """Download, cache and match the Lambert et al. (2018) TF list."""

    URL = "http://humantfs.ccbr.utoronto.ca/download/v_1.01/TF_names_v_1.01.txt"
    CACHE_NAME = "lambert2018_TF_names_v_1.01.txt"
    # prefix of the matched lists: <PREFIX>_tfs_in_<rna stem>.txt
    PREFIX = "lambert2018"
    USER_AGENT = "python-urllib (tf-list script)"

    def __init__(self, outdir: str):
        self.outdir = outdir
        os.makedirs(outdir, exist_ok=True)
        self.cache = os.path.join(outdir, self.CACHE_NAME)

    def download(self) -> str:
        """The cached list; downloaded on first use."""
        if not os.path.exists(self.cache):
            request = urllib.request.Request(self.URL, headers={"User-Agent": self.USER_AGENT})
            with urllib.request.urlopen(request, timeout=60) as response:
                data = response.read()
            with open(self.cache, "wb") as handle:
                handle.write(data)
            print(f"downloaded {self.URL} -> {self.cache} ({len(data)} bytes)")
        else:
            print(f"using cached {self.cache}")
        return self.cache

    def names(self) -> List[str]:
        """TF symbols of the list, unique, in file order."""
        with open(self.download()) as handle:
            names = [line.strip() for line in handle if line.strip()]
        seen, unique = set(), []
        for name in names:
            if name not in seen:
                seen.add(name)
                unique.append(name)
        return unique

    @staticmethod
    def symbols_of(adata: ad.AnnData) -> np.ndarray:
        """Gene symbols: ``var['gene_name']`` when present, else var_names."""
        if "gene_name" in adata.var:
            return adata.var["gene_name"].astype(str).values
        return np.asarray(adata.var_names)

    def match(self, adata: ad.AnnData) -> Tuple[List[str], List[str]]:
        """TFs found in the data (as var_names) and those not found."""
        tfs = self.names()
        symbols = self.symbols_of(adata)
        by_symbol = {}
        for var_name, symbol in zip(adata.var_names, symbols):
            by_symbol.setdefault(symbol, var_name)
            by_symbol.setdefault(var_name, var_name)
        found = [by_symbol[t] for t in tfs if t in by_symbol]
        missing = [t for t in tfs if t not in by_symbol]
        return found, missing

    def write(self, rna_path: str) -> str:
        """Write the matched TFs of ``rna_path``; report coverage."""
        adata = ad.read_h5ad(rna_path)
        found, missing = self.match(adata)
        stem = os.path.splitext(os.path.basename(rna_path))[0]
        out = os.path.join(self.outdir, f"{self.PREFIX}_tfs_in_{stem}.txt")
        with open(out, "w") as handle:
            handle.write("\n".join(found) + "\n")
        with open(os.path.join(self.outdir, f"{self.PREFIX}_tfs_missing_in_{stem}.txt"), "w") as handle:
            handle.write("\n".join(missing) + "\n")
        X = adata.X if sp.issparse(adata.X) else sp.csr_matrix(adata.X)
        detected = np.asarray((X > 0).sum(axis=0)).ravel()
        idx = adata.var_names.get_indexer(found)
        print(
            f"{len(self.names())} TFs in the list; {len(found)} in {rna_path}, "
            f"{len(missing)} not found\n"
            f"detected in >= 20 cells: {(detected[idx] >= 20).sum()}, "
            f"in 0 cells: {(detected[idx] == 0).sum()}\n"
            f"wrote {out}"
        )
        return out

    @classmethod
    def main(cls, argv: Optional[Sequence[str]] = None) -> None:
        parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
        parser.add_argument("--rna", required=True, help="raw RNA h5ad")
        parser.add_argument("--outdir", default="sample_data/Glue/tf_lists")
        parser.add_argument(
            "--source",
            choices=sorted(cls.SOURCES),
            default="lambert2018",
            help="lambert2018: human (Lambert et al. 2018); "
            "scenic_mm: mouse (pySCENIC allTFs_mm.txt)",
        )
        args = parser.parse_args(argv)
        cls.SOURCES[args.source](args.outdir).write(args.rna)


class ScenicMouseTFList(TFList):
    """The mouse TF list of pySCENIC (Aibar et al. 2017; aertslab
    cisTarget resources, ``allTFs_mm.txt``): 1,860 mouse TF symbols, for
    the mouse datasets (SNARE-seq, SHARE-seq)."""

    URL = "https://resources.aertslab.org/cistarget/tf_lists/allTFs_mm.txt"
    CACHE_NAME = "scenic_allTFs_mm.txt"
    PREFIX = "scenic_mm"


TFList.SOURCES = {"lambert2018": TFList, "scenic_mm": ScenicMouseTFList}


if __name__ == "__main__":
    TFList.main()
