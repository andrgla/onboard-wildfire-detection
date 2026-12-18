"""Atmosfæretap etter ITU-R P.618/P.676 (gasser, skyer, regn; uten scintillasjon) for lenkene i oppgaven.

Kjør fra model/link/ med ../../.venv/bin/python itu_losses.py (trenger pakken `itur`, som implementerer
ITU-R P.618-13 og P.676-12). Ingen ML. Tallene går inn i thesis/thesis_text/sections/variables.typ (// Atmosfæretap).
  - D2D: 2.185 GHz (midt i 3GPP n256 nedlink 2170–2200 MHz) ved testområdet (fire_center), 10° og 90° elevasjon.
  - X-bånd: 8.2 GHz ved 5° elevasjon fra Svalbard (kjernestasjonen i 198 av 201 passeringer) og Awarua (KSAT, alle 201).
Tropospherisk scintillasjon er utelatt (P.618 gjelder 4–55 GHz og trenger antennediameter), ionosfærisk (P.531) likeså.
"""
import warnings

import itur

warnings.filterwarnings("ignore")

CASES = [
    ("D2D testområdet", -33.1, 150.2, 2.185, 10),
    ("D2D testområdet", -33.1, 150.2, 2.185, 90),
    ("X-bånd Svalbard", 78.23, 15.40, 8.2, 5),
    ("X-bånd Awarua", -46.50, 168.36, 8.2, 5),
]

for name, lat, lon, f, el in CASES:
    print("{} {} GHz, elevasjon {}°".format(name, f, el))
    for p in (1, 0.1, 0.01):
        g, c, r, _, t = itur.atmospheric_attenuation_slant_path(lat, lon, f, el, p, 1.0, return_contributions=True,
                                                               include_scintillation=False)
        print("  overskredet {:>5}% av tiden: gass {:.2f}  sky {:.2f}  regn {:.2f}  sum {:.2f} dB".format(
            p, g.value, c.value, r.value, t.value))
