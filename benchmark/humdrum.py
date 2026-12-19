# MusicXML to **kern with Verovio, its input musicxml-hum (Craig Sapp's musicxml2hum, of humlib): the file named first is
# read and the second written; the exit status is 1 when Verovio gives no **kern (a crash of Verovio ends the process
# otherwise). With --voices, for a file on which musicxml2hum crashes: it crashes on a note without a voice, which
# MusicXML allows, and mixes up the voices of a stave whose numbers leave a gap (voices 6 and 7 of the second stave of a
# piano part, without 5, as MuseScore numbers them).
# Voices are only names of layers, so they are named again, in the text passed to Verovio, the file unchanged: in
# each part 1, 2, ..., by the stave of their first note, then in the order they first appear (a voice that crosses
# to another stave stays one voice); a note without a voice is in the layer the <backup> elements before it in its bar
# make (the first layer before any, the second after one, ...).
import sys
import xml.etree.ElementTree as ET
import verovio

# the elements of a note that come before its voice, in the order of the MusicXML 4.0 schema
BEFORE_VOICE = {"grace", "cue", "chord", "pitch", "unpitched", "rest", "duration", "tie", "instrument", "footnote", "level"}

def rename_voices(part):
    layers = []  # (element, layer) of every note and forward of the part
    for measure in part.findall("measure"):
        backups = 0
        for e in measure:
            if e.tag == "backup":
                backups += 1
            elif e.tag in ("note", "forward"):
                staff = int(e.findtext("staff") or 1)
                voice = e.findtext("voice")
                layers.append((e, staff, ("voice", voice) if voice is not None else ("layer", backups)))
    first = {}
    for i, (_, staff, layer) in enumerate(layers):
        first.setdefault(layer, (staff, i))
    names = {layer: str(n + 1) for n, layer in enumerate(sorted(first, key=lambda l: first[l]))}
    for e, _, layer in layers:
        voice = e.find("voice")
        if voice is None:
            children = list(e)
            before = BEFORE_VOICE if e.tag == "note" else {"duration", "footnote", "level"}
            voice = ET.Element("voice")
            e.insert(max((i + 1 for i, c in enumerate(children) if c.tag in before), default=0), voice)
        voice.text = names[layer]

voices = "--voices" in sys.argv[1:]
source, target = [a for a in sys.argv[1:] if a != "--voices"]
root = ET.parse(source).getroot()
if voices:
    for part in root.findall("part"):
        rename_voices(part)
toolkit = verovio.toolkit()
toolkit.setInputFrom("musicxml-hum")
loaded = toolkit.loadData(ET.tostring(root, encoding="unicode"))
kern = toolkit.getHumdrumBuffer() if loaded else ""
if not kern.strip():
    sys.exit(1)
with open(target, "w", encoding="utf-8") as f:
    f.write(kern)
