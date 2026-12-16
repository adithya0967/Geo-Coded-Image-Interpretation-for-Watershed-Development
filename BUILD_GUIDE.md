# Build guide for two members: Geo-Coded Image Interpretation for Watershed Development

A start-to-finish build plan for two members using Antigravity, covering
the full problem statement: geo-coded photo interpretation, 30 m
satellite layers, thematic maps, change monitoring, a map dashboard,
decision-support output, and a satellite image-enhancement module.
Nothing is cut; the work is split so each member has a full lane.

## Work split

Two lanes. Member 1 owns the data side (field, satellite, GIS). Member 2
owns the model and everything the stakeholder sees (classifier, linking,
dashboard). Put real names in the first column.

| Member \| Lane \| Owns \| Hands over \|

| --- \| --- \| --- \| --- \|

| 1: Field and GIS \| Data, satellite layers, land and water maps \|
  Study area and watershed boundary, stakeholder contact, field photos
  with structure and condition notes, Sentinel-2 or SRISHTI-DRISHTI and
  elevation download, NDVI, NDWI, MNDWI, land-use map, drainage and
  terrain, change between dates, sampling values at photo points, repo
  and README \| photos.geojson, data/processed/ rasters, samples.csv \|

| 2: ML, integration and output \| Interpretation, cross-check,
  dashboard, enhancement \| Structure classifier and condition
  classifier, linking photos to pixels, photo-versus-satellite
  cross-check, change around each structure, thematic map products,
  Flask and Leaflet dashboard, ranked list of sites, image-enhancement
  module, decision-support report \| predictions.csv, flags.csv,
  dashboard, maps, accuracy report \|

Shared work, done together: the first stakeholder visit, field days (two
people photograph faster and safer), labelling photos, the evaluation,
the report, slides and viva preparation. Split the report by section:
Member 1 writes problem, data, satellite method and limits; Member 2
writes classifier, cross-check, dashboard and results.

### Coverage of the problem statement

Each expected solution in the problem statement has an owner and a
phase.

| Expected solution \| Delivered by \| Phase \|

| --- \| --- \| --- \|

| Integrated geospatial visualisation framework \| Pipeline plus
  dashboard that overlays photos on satellite layers and the watershed
  boundary \| 2 to 6 \|

| Improved geo-coded image interpretation \| Structure and condition
  classifiers, each photo linked to its satellite pixel \| 4, 5 \|

| Thematic maps and visualisation products \| Land-use, drainage,
  vegetation, intervention and change maps \| 3, 6 \|

| Enhanced monitoring and assessment \| Change around each structure,
  photo-versus-satellite cross-check \| 5 \|

| Scientific support for decision-making \| Ranked list of sites to
  inspect first, flagged sites, written report \| 6, 9 \|

| Scalable, cost-effective approach \| Free data and open tools; study
  area and label sets are settings, not code \| 1 to 6 \|

| Strengthening use of SRISHTI-DRISHTI \| Built on its 30 m data, with a
  written note on what it gave and what it lacked \| 3, 9 \|

Split the report by section: Member 1 writes problem, study area, data,
satellite methods and limits; Member 2 writes classifiers, cross-check,
dashboard, enhancement, results and decision support. Shared work, done
together: the first stakeholder visit, field days, labelling photos, the
evaluation, and viva preparation.

## Data formats and setup

Agree these files on day one so both members can work in parallel.

| File \| Written by \| Read by \| Columns \|

| --- \| --- \| --- \| --- \|

| data/photos.geojson \| 1 \| 2 \| photo_id, site_id, date, lat, lon,
  file, structure, condition (hand labels; condition may be blank) \|

| data/samples.csv \| 1 \| 2 \| photo_id, date, ndvi, ndwi, mndwi,
  landuse, ndvi_change, ndwi_change \|

| data/predictions.csv \| 2 \| 2 \| photo_id, structure, confidence,
  condition, condition_confidence \|

| data/flags.csv \| 2 \| 2 \| photo_id, reason \|

Use EPSG:4326 (longitude, latitude) for point files. Keep photo_id
identical everywhere, for example the image file name without extension.

Install the Antigravity IDE, Python 3.11, Git and QGIS. On Windows use
64-bit Windows 10 or 11 and install on the C: drive.

One GitHub repository, branches member-1 and member-2, merged to main by
pull request. Put data/raw/ and data/processed/ in .gitignore and share
big files by drive.

Virtual environment, then install: rasterio geopandas numpy pandas
pillow pyproj scikit-learn tensorflow flask matplotlib pyyaml.

Create the folders and the rules file below. Keep command approval on,
read each agent plan, and run the code yourself.

watershed-project/ README.md rules.md config.yaml data/ raw/ satellite
tiles, elevation, original photos (not in git) processed/ NDVI, NDWI,
drainage, clipped rasters (not in git) photos.geojson samples.csv
predictions.csv flags.csv src/ photos/ satellite/ model/ link/
dashboard/ reports/

Paste into rules.md and tell every agent to read it first:

Project: Geo-Coded Image Interpretation for Watershed Development
(college project). Goal: classify geo-tagged field photos of watershed
structures, link each photo to satellite layers, flag disagreements,
show results on a web map. Rules: - Free, open-source libraries only.
Python 3.11. - Never invent data, labels or accuracy numbers. If data is
missing, say so. - Follow the file formats in the README. - Split train
and test photos by site_id, never at random. - Keep each change small.
Explain the plan before editing files. - One docstring and one test per
function.

## Step-by-step build

Nine phases. Each has an owner, a "done when" test, steps, and a starter
prompt for Antigravity. Phases 1 and 2 are the bottleneck: without real
photos from several sites the classifier has nothing to learn from. Read
each agent plan before accepting it and run the code yourself.

### Phase 1: Study area and label set (both, with the guide)

Done when: the guide approves one study area and a written label list.

Pick a small watershed within day-trip distance with a few check dams,
farm ponds or trenches. If none is reachable, use water structures near
the college and say so in the report.

Visit once, meet a watershed or agriculture officer or a panchayat
member, and ask how they check structures today and what they would want
on a map.

Email NRSC or the SRISHTI-DRISHTI helpdesk about data access for a
student team. Keep the reply.

Write three label lists: structure (check_dam, farm_pond, trench,
drainage_line, other), condition (intact, damaged, silted), and land use
for the satellite map (water, vegetation, crop_or_open, built_up,
barren). Agree them with a stakeholder.

### Phase 2: Collect photos (Member 1 leads, both go)

Done when: a few hundred photos from five to ten distinct sites, each
with a row in the notes sheet.

GPS on. For each structure take one wide and one close shot, same order
every time.

Note date, site name, structure type and condition in a shared sheet
right after each photo.

Also photograph 20 or more plain land-cover points (crop, scrub, water,
built-up). These check the satellite land-use map later.

Copy photos by cable or Drive original. WhatsApp strips GPS.

Re-photograph the same sites on a later visit to get before-and-after
pairs.

Build photos.geojson from the GPS tags.

from PIL import Image

def photo_meta(path): exif = Image.open(path).getexif() gps =
exif.get_ifd(0x8825) if not gps: return None \# no GPS: reject def
deg(v, ref): d = float(v\[0\]) + float(v\[1\]) / 60 + float(v\[2\]) /
3600 return -d if ref in ("S", "W") else d return {"lat": deg(gps\[2\],
gps\[1\]), "lon": deg(gps\[4\], gps\[3\]), "date":
exif.get_ifd(0x8769).get(0x9003)}

Prompt: "Read rules.md. In src/photos/, read every JPG in
data/raw/photos/, extract GPS and date from EXIF, join notes.csv on
photo_id, write data/photos.geojson, and list photos without GPS
separately. Add one test."

### Phase 3: Satellite and terrain layers (Member 1)

Done when: NDVI, NDWI, MNDWI, a land-use map, drainage and change
rasters exist for at least two dates.

Download cloud-free Sentinel-2 L2A scenes for two or more dates (dry
season and after monsoon), or SRISHTI-DRISHTI data if you got access.
Download SRTM elevation.

Clip to the watershed boundary (Bhuvan or state data, else digitise in
QGIS).

NDVI = (B8 − B4) / (B8 + B4); NDWI = (B3 − B8) / (B3 + B8); MNDWI = (B3
− B11) / (B3 + B11), with the 20 m band B11 resampled to 10 m. Compute
from original bands.

Land-use map: classify with the five land-use labels using training
points you mark in QGIS (a random forest on the bands and indices
works), and check it against your field land-cover points.

Drainage lines in QGIS: fill sinks, flow direction, flow accumulation.

Change maps: difference of NDVI and NDWI between dates.

import rasterio

def read(p): with rasterio.open(p) as s: return
s.read(1).astype("float32"), s.profile

red, prof = read("data/raw/B04.tif"); nir, \_ =
read("data/raw/B08.tif"); green, \_ = read("data/raw/B03.tif") ndvi =
(nir - red) / (nir + red + 1e-6) ndwi = (green - nir) / (green + nir +
1e-6) prof.update(dtype="float32", count=1) for name, arr in (("ndvi",
ndvi), ("ndwi", ndwi)): with
rasterio.open(f"data/processed/{name}\_2026-01.tif", "w", \*\*prof) as
d: d.write(arr, 1)

Prompt: "Read rules.md. In src/satellite/, compute NDVI, NDWI and MNDWI
from Sentinel-2 band files, clip to data/watershed.geojson, and save
GeoTIFFs named by index and date. Add a function that subtracts two
dates, and a random-forest land-use classifier trained on points from
data/landuse_points.geojson that reports accuracy on held-out points."

### Phase 4: Train the classifier (Member 2)

Done when: two saved models (structure and condition), predictions.csv,
and accuracy plus confusion matrix for each on sites the model never
saw.

Folders by label; keep site_id for every file.

Split by site with GroupShuffleSplit.

Fine-tune pretrained MobileNetV2: train the new top layer, then unfreeze
the last layers at a low learning rate. Use free Colab GPU if the laptop
is slow.

Run the same pipeline twice: once on the structure column, once on
condition. Skip photos with a blank condition for the second run.

Report accuracy, confusion matrix and a few wrong examples for each. If
a class has too few photos, collect more before merging classes.

import tensorflow as tf from sklearn.model_selection import
GroupShuffleSplit

train_idx, test_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.3,
random_state=42) .split(df, groups=df\["site_id"\])) base =
tf.keras.applications.MobileNetV2(input_shape=(224, 224, 3),
include_top=False, weights="imagenet") base.trainable = False model =
tf.keras.Sequential(\[ tf.keras.layers.RandomFlip("horizontal"),
tf.keras.layers.RandomZoom(0.1), tf.keras.layers.Rescaling(1 / 127.5,
offset=-1), base, tf.keras.layers.GlobalAveragePooling2D(),
tf.keras.layers.Dropout(0.3), tf.keras.layers.Dense(n_classes,
activation="softmax")\]) model.compile(optimizer="adam",
loss="sparse_categorical_crossentropy", metrics=\["accuracy"\])

Prompt: "Read rules.md. In src/model/, write train(label_column) that
builds a tf.data pipeline from data/photos.geojson, splits by site_id,
trains a MobileNetV2 classifier, and writes an accuracy report and
confusion matrix image. Run it for structure and for condition, then
write both predictions and confidences to data/predictions.csv. Print
class counts first and warn if any class has fewer than 30 photos.
Report only numbers you computed."

### Phase 5: Link and cross-check (Member 1 samples, Member 2 flags)

Done when: samples.csv and flags.csv exist and you have looked at every
flagged photo.

Member 1: for each photo and date, average a 3 by 3 pixel window at its
location and write samples.csv, including the change values around the
structure.

Member 2: put thresholds in config.yaml, set from your own sample
points. Examples: a filled pond or check dam where NDWI and MNDWI are
clearly low; a photo of dense vegetation where NDVI is very low; a
structure labelled silted in the photo while the satellite shows no
change in the buffer.

Write each disagreement to flags.csv with a plain reason.

Open every flagged photo and decide whether the photo, label, GPS or
satellite is wrong.

import numpy as np, rasterio from pyproj import Transformer

def sample(path, lon, lat): with rasterio.open(path) as s: x, y =
Transformer.from_crs("EPSG:4326", s.crs, always_xy=True).transform(lon,
lat) r, c = s.index(x, y) w = rasterio.windows.Window(c - 1, r - 1, 3,
3) return float(np.nanmean(s.read(1, window=w, boundless=True,
fill_value=np.nan)))

Prompt: "Read rules.md. In src/link/, sample a 3x3 mean from every
raster in data/processed/ at every photo in photos.geojson and write
samples.csv with the agreed columns. Then read thresholds from
config.yaml and write flags.csv with a plain reason for each
disagreement between predictions.csv and the satellite values."

### Phase 6: Dashboard (Member 2)

Done when: one web page shows photo markers on the layers, a popup with
photo, labels and flags, the thematic maps, and a ranked list; the map
products are also exported as images.

Flask app, one route merging the four data files into JSON.

Leaflet map with boundary, drainage and a marker per photo, coloured by
structure, with a second colouring by condition.

Thematic layers with a toggle each: land use, drainage, vegetation
(NDVI), water (NDWI), interventions (the structure markers), and change.
Export each as a PNG with legend and scale for the report.

Popup: photo, structure and condition with confidences, satellite
values, flag.

Sites to inspect first: score points for a flag, a damaged or silted
condition, low confidence and large change; write the rule in the
README.

A short stakeholder report page or PDF listing flagged sites with map
and photo.

Prompt: "Read rules.md. In src/dashboard/, build a Flask app serving a
Leaflet map from photos.geojson, predictions.csv, samples.csv and
flags.csv, with a toggle for each raster in static/overlays/, a popup
per photo, and a ranked list using the README scoring rule. Add a route
that exports a PDF report of the top 10 sites. Check the page in the
browser for console errors."

### Phase 7: Evaluate honestly (both)

Done when: every claim in the report has a number or example behind it.

Structure and condition classifiers: accuracy and confusion matrix on
unseen sites.

Satellite land-use map: accuracy against your field land-cover points.

Of the flags, how many were real problems and how many false alarms.

Show the dashboard to an officer, panchayat member or the guide and
write down their feedback, including criticism.

State limits: pixel size, photo count, and what was not tested.

### Phase 8: Satellite image enhancement (Member 2)

Done when: a side-by-side original and enhanced image for the study
area, tested against field photos, with a short note on where it helped
and where it invented detail.

Use an open Sentinel-2 super-resolution model such as SEN2SR or OpenSR
(10 m to 2.5 m), following its own README. These models target
Sentinel-2, not the 30 m SRISHTI-DRISHTI layer, so run them on your
Sentinel-2 scenes.

Show enhanced images as a visual aid next to the original. Compute NDVI,
NDWI and MNDWI only from original bands.

Check the enhanced image at known structures against your field photos.
If a structure appears in the enhanced image but not in the photo,
record it as hallucinated detail.

Add an on/off layer for the enhanced image in the dashboard, labelled as
enhanced.

Prompt: "Read rules.md. In src/enhance/, load the SEN2SR model following
its README, enhance the clipped RGB and NIR bands of one Sentinel-2
scene, save the result to data/processed/enhanced/, and write a
side-by-side PNG. Do not feed the output into any index calculation."

One caution: super-resolution models can add detail that is not on the
ground, so every enhanced result must be checked against the photos
before it is shown to anyone.

### Phase 9: Report, demo and viva (both)

Done when: report, updated slides and a rehearsed 5-minute demo are
ready.

Turn the project brief into the report: problem, gap, method, data,
results, limits, stakeholder feedback, SDG mapping.

Add a decision-support section: the ranked sites, flagged photos and
what an officer should do with them.

Add a short note on what SRISHTI-DRISHTI gave you and what it lacked.

Update the presentation with real results and real dashboard
screenshots, and the pitch script with final numbers.

Rehearse: open the dashboard, click a flagged photo, show the ranked
list and a thematic map.

Viva questions: what already exists, what is new, how accuracy was
tested, what the pixel limit means, why photos still matter, why
enhanced images are not used for the indices.

## Checks, risks and what to cut

Before Member 2 trains: every class has at least 30 photos and site_id
is filled for every photo.

Before the dashboard: all four data files open and use the agreed
columns.

Before the demo: the dashboard runs from a clean checkout of main on the
other member's laptop.

| Risk \| Fallback \|

| --- \| --- \|

| SRISHTI-DRISHTI data cannot be downloaded \| Use free Sentinel-2 or
  Landsat data and say so in the report \|

| No watershed works within reach \| Use water structures near the
  college as stand-ins, stated plainly \|

| Too few labelled photos, especially for condition \| Collect more
  photos before merging classes; report accuracy honestly \|

| Cloud cover on chosen dates \| Pick clearer dates or widen the window
  \|

| Enhancement invents detail \| Use it only as a visual aid, check
  against photos, never feed it into indices \|

| Agent code runs but numbers look odd \| Check one result by hand in
  QGIS \|

| One member is blocked or ill \| The other can read the shared file
  formats and carry on \|

| The scope is large for two people \| Work in phase order. Keep a
  written list of what is finished, and raise anything slipping with the
  guide early, not at the end \|

With Antigravity, give each agent one small task, tell it to read
rules.md first, review its plan before it edits files, and run the code
yourself. Evaluation numbers must come from your own runs.
