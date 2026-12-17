"""Bütün grup analizlerini çalıştırır: python -m src.grup.calistir"""
from . import aslihan, gorsel, ilkin, seda, suleyman

MODULLER = [suleyman, seda, ilkin, aslihan]


def run_all(verbose=True):
    res = {}
    for m in MODULLER:
        res[m.UYE] = m.analiz()
        if verbose:
            print(f"✓ {m.AD}: {m.KONU}")
    res["gorsel"] = gorsel.analiz()
    return res


if __name__ == "__main__":
    run_all()
