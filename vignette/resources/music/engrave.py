# Engraves the music examples of the vignette with Verovio (Pugin, Zitellini and Roland, 2014), each source file of
# this folder to a PDF of the same name, and writes the tune in MEI and MusicXML from its notes, so that the five
# formats of the tune can be checked to give the same notes; and the tune with two verses of words, the song, in MEI
# and MusicXML, checked against song.krn.
#
# Run from this folder, with Verovio installed (pip install verovio) and rsvg-convert on the path:
#   python engrave.py
import json
import os
import subprocess

import verovio

HERE = os.path.dirname(os.path.abspath(__file__))

# Ah ! vous dirai-je, maman: (letter, octave, duration in crotchets) for each note, bar by bar
TUNE = [[("c", 4, 1), ("c", 4, 1), ("g", 4, 1), ("g", 4, 1)],
        [("a", 4, 1), ("a", 4, 1), ("g", 4, 2)],
        [("f", 4, 1), ("f", 4, 1), ("e", 4, 1), ("e", 4, 1)],
        [("d", 4, 1), ("d", 4, 1), ("c", 4, 2)]]


def tune_mei():
    """The tune in MEI: a note element for each note, its letter, octave and duration as attributes."""
    names = {1: "4", 2: "2"}
    bars = []
    for n, bar in enumerate(TUNE, start=1):
        notes = "".join(f'<note pname="{p}" oct="{o}" dur="{names[d]}"/>' for p, o, d in bar)
        right = ' right="end"' if n == len(TUNE) else ""
        bars.append(f'      <measure n="{n}"{right}><staff n="1"><layer n="1">{notes}</layer></staff></measure>')
    return "\n".join([
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<mei xmlns="http://www.music-encoding.org/ns/mei" meiversion="5.1">',
        '  <meiHead><fileDesc><titleStmt><title>Ah ! vous dirai-je, maman</title></titleStmt><pubStmt/></fileDesc></meiHead>',
        '  <music><body><mdiv><score>',
        '    <scoreDef meter.count="4" meter.unit="4" keysig="0">',
        '      <staffGrp><staffDef n="1" lines="5" clef.shape="G" clef.line="2"/></staffGrp>',
        '    </scoreDef>',
        '    <section>',
        *bars,
        '    </section>',
        '  </score></mdiv></body></music>',
        '</mei>', ""])


def tune_musicxml():
    """The tune in MusicXML: each note with its pitch, its duration in divisions of a crotchet, and its type."""
    types = {1: "quarter", 2: "half"}
    lines = ['<?xml version="1.0" encoding="UTF-8"?>',
             '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" "http://www.musicxml.org/dtds/partwise.dtd">',
             '<score-partwise version="4.0">',
             '  <part-list>',
             '    <score-part id="P1"><part-name>Voice</part-name></score-part>',
             '  </part-list>',
             '  <part id="P1">']
    for n, bar in enumerate(TUNE, start=1):
        lines.append(f'    <measure number="{n}">')
        if n == 1:
            lines += ['      <attributes>',
                      '        <divisions>1</divisions>',
                      '        <key><fifths>0</fifths></key>',
                      '        <time><beats>4</beats><beat-type>4</beat-type></time>',
                      '        <clef><sign>G</sign><line>2</line></clef>',
                      '      </attributes>']
        for p, o, d in bar:
            lines += ['      <note>',
                      f'        <pitch><step>{p.upper()}</step><octave>{o}</octave></pitch>',
                      f'        <duration>{d}</duration>',
                      f'        <type>{types[d]}</type>',
                      '      </note>']
        if n == len(TUNE):
            lines.append('      <barline location="right"><bar-style>light-heavy</bar-style></barline>')
        lines.append('    </measure>')
    lines += ['  </part>', '</score-partwise>', ""]
    return "\n".join(lines)


# Two verses for the tune, a syllable to each note: the French words of the 18th century and Jane Taylor's English
# words of 1806, each with its language; a hyphen joins the syllables of a word
VERSES = [("fr", "Ah! vous di-rai-je, ma-man, ce qui cau-se mon tour-ment?"),
          ("en", "Twin-kle, twin-kle, lit-tle star, how I won-der what you are!")]


def syllables(words):
    """The syllables of a verse, each with its place in its word: s (single), i (first), m (middle) or t (last)."""
    found = []
    for word in words.split():
        parts = word.split("-")
        for k, part in enumerate(parts):
            place = "s" if len(parts) == 1 else ("i" if k == 0 else ("t" if k == len(parts) - 1 else "m"))
            found.append((part, place))
    return found


def song_mei():
    """The tune with its two verses in MEI: under each note a verse element for each verse, holding its syllable."""
    names = {1: "4", 2: "2"}
    verses = [(lang, syllables(words)) for lang, words in VERSES]
    bars = []
    k = 0
    for n, bar in enumerate(TUNE, start=1):
        notes = []
        for p, o, d in bar:
            sung = []
            for v, (lang, syls) in enumerate(verses, start=1):
                text, place = syls[k]
                con = ' con="d"' if place in "im" else ""
                sung.append(f'<verse n="{v}" xml:lang="{lang}"><syl wordpos="{place}"{con}>{text}</syl></verse>')
            notes.append(f'          <note pname="{p}" oct="{o}" dur="{names[d]}">{"".join(sung)}</note>')
            k += 1
        right = ' right="end"' if n == len(TUNE) else ""
        bars += [f'      <measure n="{n}"{right}><staff n="1"><layer n="1">', *notes, '      </layer></staff></measure>']
    return "\n".join([
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<mei xmlns="http://www.music-encoding.org/ns/mei" meiversion="5.1">',
        '  <meiHead><fileDesc><titleStmt><title>Ah ! vous dirai-je, maman</title></titleStmt><pubStmt/></fileDesc></meiHead>',
        '  <music><body><mdiv><score>',
        '    <scoreDef meter.count="4" meter.unit="4" keysig="0">',
        '      <staffGrp><staffDef n="1" lines="5" clef.shape="G" clef.line="2"/></staffGrp>',
        '    </scoreDef>',
        '    <section>',
        *bars,
        '    </section>',
        '  </score></mdiv></body></music>',
        '</mei>', ""])


def song_musicxml():
    """The tune with its two verses in MusicXML: each note with a lyric element for each verse."""
    types = {1: "quarter", 2: "half"}
    syllabic = {"s": "single", "i": "begin", "m": "middle", "t": "end"}
    verses = [(lang, syllables(words)) for lang, words in VERSES]
    lines = tune_musicxml().splitlines()
    out = []
    k = 0
    for line in lines:
        out.append(line)
        if line.strip().startswith("<type>"):
            for v, (lang, syls) in enumerate(verses, start=1):
                text, place = syls[k]
                out.append(f'        <lyric number="{v}"><syllabic>{syllabic[place]}</syllabic>'
                           f'<text xml:lang="{lang}">{text}</text></lyric>')
            k += 1
    return "\n".join(out) + "\n"


def note_values_krn():
    """A semibreve, two minims, four crotchets, eight quavers and sixteen semiquavers, each bar over its rests."""
    lines = ["!! Each note value, a bar of each, over the rest of the same length", "**kern\t**kern",
             "*clefG2\t*clefG2", "*M4/4\t*M4/4"]
    for n, (value, count) in enumerate([(1, 1), (2, 2), (4, 4), (8, 8), (16, 16)], start=1):
        lines.append(f"={n}\t={n}")
        for k in range(count):
            beam = ""
            if value >= 8:
                group = 2 if value == 8 else 4
                beam = "L" if k % group == 0 else ("J" if k % group == group - 1 else "")
            lines.append(f"{value}r\t{value}b{beam}")
    lines += ["==\t==", "*-\t*-", ""]
    return "\n".join(lines)


def engrave(name, data, width=2100, scale=40, left=20):
    """The music `data` engraved on one system as name.pdf: SVG from Verovio, then PDF from rsvg-convert."""
    tk = verovio.toolkit()
    tk.setOptions({"pageWidth": width, "scale": scale, "adjustPageHeight": True, "breaks": "none",
                   "header": "none", "footer": "none", "pageMarginTop": 20, "pageMarginBottom": 20,
                   "pageMarginLeft": left, "pageMarginRight": 20})
    if not tk.loadData(data):
        raise RuntimeError(f"Verovio could not read {name}")
    svg = os.path.join(HERE, name + ".svg")
    with open(svg, "w") as io:
        io.write(tk.renderToSVG(1))
    subprocess.run(["rsvg-convert", "-f", "pdf", "-o", os.path.join(HERE, name + ".pdf"), svg], check=True)
    os.remove(svg)
    return tk


def notes_of(data):
    """The notes Verovio reads in `data`, in order of time: (onset in milliseconds, MIDI pitch, duration)."""
    tk = verovio.toolkit()
    tk.setOptions({"breaks": "none"})
    if not tk.loadData(data):
        raise RuntimeError("Verovio could not read the data")
    found = []
    timemap = tk.renderToTimemap()
    for event in (json.loads(timemap) if isinstance(timemap, str) else timemap):
        for note in event.get("on", []):
            v = tk.getMIDIValuesForElement(note)
            found.append((v["time"], v["pitch"], v["duration"]))
    return sorted(found)


def read(name):
    with open(os.path.join(HERE, name)) as io:
        return io.read()


if __name__ == "__main__":
    with open(os.path.join(HERE, "tune.mei"), "w") as io:
        io.write(tune_mei())
    with open(os.path.join(HERE, "tune.musicxml"), "w") as io:
        io.write(tune_musicxml())
    with open(os.path.join(HERE, "values.krn"), "w") as io:
        io.write(note_values_krn())

    # the tune in five formats: the same notes, at the same times
    formats = ["tune.krn", "tune.abc", "tune.mei", "tune.musicxml", "tune.pae"]
    reference = notes_of(read(formats[0]))
    for name in formats[1:]:
        found = notes_of(read(name))
        print(f"{name}: {len(found)} notes, {'the same as' if found == reference else 'NOT the same as'} tune.krn")
    for name in formats:
        print(f"{name}: {len(read(name).splitlines())} lines")

    # the tune with its two verses, in Humdrum, MEI and MusicXML: the notes of the tune again
    with open(os.path.join(HERE, "song.mei"), "w") as io:
        io.write(song_mei())
    with open(os.path.join(HERE, "song.musicxml"), "w") as io:
        io.write(song_musicxml())
    for name in ["song.krn", "song.mei", "song.musicxml"]:
        found = notes_of(read(name))
        print(f"{name}: {len(found)} notes, {'the same as' if found == reference else 'NOT the same as'} tune.krn")

    widths = {"clefs.krn": 900, "accidentals.krn": 1100, "values.krn": 2600, "rhythm.krn": 1500, "piano.krn": 1800,
              "transposition.krn": 1100, "tune.krn": 1500, "roadmap.mei": 1700, "marks.mei": 1900,
              "abbreviations.mei": 1500, "song.krn": 2600}
    for name, width in widths.items():
        engrave(name.rsplit(".", 1)[0], read(name), width=width, left=140 if name == "transposition.krn" else 20)
        print("engraved", name)
