"""Bundled reference photos for the swipe matcher, so comparing works offline.

Two steps, run from the repository root:

  python client/scripts/fetch_reference_photos.py candidates --out <dir>
      Downloads a few of iNaturalist's curated photos per species into
      <dir>/<Species>/, only ones licensed CC0 or CC BY (the app has ads and a purchase, so
      non-commercial licences are out), with a candidates.json of where
      each came from. Look through them and note the clearest one.

  python client/scripts/fetch_reference_photos.py build --out <dir> --picks picks.json
      picks.json maps species to the chosen candidate's number
      ({"European_Robin": 0, ...}; a species left out uses candidate 0).
      Resizes each pick into client/assets/reference/, and writes
      client/assets/reference/credits.json and
      client/src/domain/referencePhotos.js (the require() map the app uses).

Species, the user agent and the downloader come from
model/build/download_uk_bird_images.py.
Needs Pillow.
"""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = ROOT / "client" / "assets" / "reference"
MODULE_PATH = ROOT / "client" / "src" / "domain" / "referencePhotos.js"
LABELS_PATH = ROOT / "client" / "assets" / "labels.json"

CANDIDATES_PER_SPECIES = 4
LONG_SIDE_PX = 480
JPEG_QUALITY = 80

def load_downloader():
    path = ROOT / "model" / "build" / "download_uk_bird_images.py"
    spec = importlib.util.spec_from_file_location("downloader", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


INAT_TAXA_URL = "https://api.inaturalist.org/v1/taxa"
# iNaturalist licence codes a commercial app can ship.
INAT_LICENCES = {"cc0": "CC0", "cc-by": "CC BY 4.0"}


def inat_get_json(dl, url, params=None):
    import urllib.parse
    import urllib.request
    query = f"?{urllib.parse.urlencode(params)}" if params else ""
    req = urllib.request.Request(f"{url}{query}", headers={"User-Agent": dl.USER_AGENT})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def creator_from(attribution):
    # "(c) Jane Doe, some rights reserved (CC BY)" -> "Jane Doe"
    text = (attribution or "").strip()
    if text.lower().startswith("(c)"):
        text = text[3:].strip()
    return text.split(",")[0].strip() or "Unknown"


def iter_licensed_photos(dl, scientific):
    """Yield (url, licence, creator, source) for a species' curated iNaturalist
    photos that are CC0 or CC BY."""
    found = inat_get_json(dl, INAT_TAXA_URL, {"q": scientific, "rank": "species", "per_page": 5})
    match = next((t for t in found.get("results", []) if t.get("name") == scientific), None)
    if not match:
        return
    time.sleep(dl.REQUEST_DELAY_SECONDS)
    taxon = inat_get_json(dl, f"{INAT_TAXA_URL}/{match['id']}")["results"][0]
    for entry in taxon.get("taxon_photos", []):
        photo = entry.get("photo") or {}
        licence = INAT_LICENCES.get(photo.get("license_code"))
        if not licence or not photo.get("url"):
            continue
        url = photo["url"].replace("/square.", "/large.")
        yield url, licence, creator_from(photo.get("attribution")), f"https://www.inaturalist.org/photos/{photo['id']}"


def candidates(out_dir):
    dl = load_downloader()
    labels = set(json.loads(LABELS_PATH.read_text(encoding="utf-8")))
    manifest = {}
    for scientific, folder in dl.SPECIES:
        if folder not in labels:
            continue
        species_dir = out_dir / folder
        species_dir.mkdir(parents=True, exist_ok=True)
        found = []
        for url, licence, creator, source in iter_licensed_photos(dl, scientific):
            dest = species_dir / f"{len(found)}.jpg"
            try:
                dl.download_image(url, dest)
            except Exception as err:  # noqa: BLE001 - skip one bad photo
                print(f"  skip {url}: {err}")
                continue
            found.append({"file": dest.name, "url": url, "licence": licence, "creator": creator, "source": source})
            if len(found) >= CANDIDATES_PER_SPECIES:
                break
            time.sleep(dl.REQUEST_DELAY_SECONDS)
        manifest[folder] = {"scientificName": scientific, "candidates": found}
        print(f"{folder}: {len(found)} candidates")
    (out_dir / "candidates.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    missing = sorted(labels - set(manifest))
    if missing:
        print("No species entry for:", ", ".join(missing))


def build(out_dir, picks_path):
    manifest = json.loads((out_dir / "candidates.json").read_text(encoding="utf-8"))
    picks = json.loads(Path(picks_path).read_text(encoding="utf-8")) if picks_path else {}
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    credits = {}
    for species, entry in sorted(manifest.items()):
        choice = picks.get(species, 0)
        if choice is None or not entry["candidates"]:
            continue
        picked = entry["candidates"][choice]
        with Image.open(out_dir / species / picked["file"]) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            img.thumbnail((LONG_SIDE_PX, LONG_SIDE_PX))
            img.save(ASSETS_DIR / f"{species}.jpg", "JPEG", quality=JPEG_QUALITY, optimize=True)
        credits[species] = {k: picked[k] for k in ("creator", "licence", "url", "source")}
    (ASSETS_DIR / "credits.json").write_text(json.dumps(credits, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        "// Generated by client/scripts/fetch_reference_photos.py. Don't edit by hand.",
        "// One bundled reference photo per species for the swipe matcher, used",
        "// when the online photo can't load. Credits: assets/reference/credits.json.",
        "import credits from '../../assets/reference/credits.json';",
        "",
        "const PHOTOS = {",
    ]
    lines += [f"  {species}: require('../../assets/reference/{species}.jpg')," for species in sorted(credits)]
    lines += [
        "};",
        "",
        "// { source, creator, licence } for a species, or null without one.",
        "export function referencePhoto(speciesId) {",
        "  const source = PHOTOS[speciesId];",
        "  if (!source) return null;",
        "  const credit = credits[speciesId] || {};",
        "  return { source, creator: credit.creator || '', licence: credit.licence || '' };",
        "}",
        "",
    ]
    MODULE_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {len(credits)} photos to {ASSETS_DIR} and {MODULE_PATH}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["candidates", "build"])
    parser.add_argument("--out", required=True, type=Path, help="working folder for downloaded candidates")
    parser.add_argument("--picks", help="JSON of species to chosen candidate number (build step)")
    args = parser.parse_args()
    if args.step == "candidates":
        candidates(args.out)
    else:
        build(args.out, args.picks)


if __name__ == "__main__":
    sys.exit(main())
