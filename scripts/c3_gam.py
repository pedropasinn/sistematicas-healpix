"""Ajuste de Poisson aditivo com nós no treino dos mesmos blocos."""
from c3_exposicoes import OUT, E
import numpy as np
import pandas as pd
import json


def main():
    pasta = OUT/"exposicoes"
    nulos = json.loads((pasta/"meta.json").read_text())["sementes"]
    t = E.carregar()
    with np.load(OUT/"atributos.npz") as a:
        np.testing.assert_array_equal(t["x"], a["x"])
        np.testing.assert_array_equal(t["d"], a["dobras"])
    obs = [t["n"]]
    for i in nulos:
        with np.load(E.MOCKS/f"mock_{i:04d}.npz") as m:
            obs.append(m["n_limpo"][t["mask"]])
    y = np.column_stack(obs)
    resultados = [[], [], []]
    for modo in ("b8", "transferencia"):
        pred = {}
        for p in (16, len(t["nomes"])):
            pred[f"gam_{p}"] = E.gam_lote(t, y, modo, p)
            print(modo, p, flush=True)
        np.savez_compressed(OUT/f"F_gam_{modo}.npz", hpix=t["h"], **{k:v[:,0] for k,v in pred.items()})
        for reg in (["sul"] if modo == "b8" else ["decals", "des"]):
            mask = np.ones(len(t["h"]), bool) if reg == "sul" else t["regiao"] == reg
            bins = E.grupos(t["x"][mask], t["f"][mask])
            for j, i in enumerate([-1]+nulos):
                d = None
                if i >= 0:
                    with np.load(E.MOCKS/f"mock_{i:04d}.npz") as m:
                        d = m["delta"][t["mask"]].astype(float)
                modelos = {k:v[:, j] for k,v in pred.items()}
                for buf, bloco in zip(resultados, E.avaliar(t, i, reg, bins, y[:, j], d, modelos)):
                    buf.extend(bloco)
    for nome, r in zip(("cls", "chi", "ganho"), resultados):
        pd.DataFrame(r).to_csv(pasta/f"{nome}_gam.csv", index=False)


if __name__ == "__main__":
    main()
