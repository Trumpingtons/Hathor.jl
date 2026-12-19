# Tests of Hathor.jl on staves written here, in the layout and encodings of PrIMuS: PrIMuS itself, which states no
# licence, is not redistributed, and Hathor is checked on it by a local run.
using Hathor, MIDI, Random, Seshat, Test

"""A folder of `n` staves in PrIMuS's layout, `package_aa/<id>/<id>.png`, `.agnostic` and `.semantic`, and a folder of a stave without its semantic file."""
function staves_folder(n::Int)
	folder = mktempdir()
	for k in n:-1:1
		id = "00000000$(k)-1_1_1"
		stave = mkpath(joinpath(folder, "package_aa", id))
		write(joinpath(stave, id * ".png"), UInt8[])
		write(joinpath(stave, "._" * id * ".png"), UInt8[])  # Mac metadata, as the archive holds it
		# as PrIMuS writes them: tokens between tabs, a tab after the last
		write(joinpath(stave, id * ".agnostic"), "clef.G-L2\taccidental.flat-L3\tnote.eighth-L$(k)\tbarline-L1\t")
		write(joinpath(stave, id * ".semantic"), "clef-G2\tkeySignature-FM\tnote-C5_eighth\tbarline\t\n")
	end
	lonely = mkpath(joinpath(folder, "package_ab", "lonely"))
	write(joinpath(lonely, "lonely.png"), UInt8[])
	write(joinpath(lonely, "lonely.agnostic"), "clef.G-L2\t")
	folder
end

"""A score of two bars in 3/4 and F major: a chord, a tie, a sharp, a second voice after a backup, a rest, a grace note, a
tempo of 90 crotchets a minute, a note of its own dynamics (50), and a sound of dynamics 80 with the pedal down before a flat."""
const MIDI_TEST_SCORE = """
<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <work><work-title>Test Score</work-title></work>
  <part-list>
    <score-part id="P1"><part-name>Piano</part-name>
      <midi-instrument id="P1-I1"><midi-channel>3</midi-channel><midi-program>1</midi-program></midi-instrument>
    </score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>2</divisions><key><fifths>-1</fifths><mode>major</mode></key><time><beats>3</beats><beat-type>4</beat-type></time></attributes>
      <direction><direction-type><words>Andante</words></direction-type><sound tempo="90"/></direction>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><type>quarter</type></note>
      <note><chord/><pitch><step>E</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><type>quarter</type></note>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>1</duration><tie type="start"/><voice>1</voice><type>eighth</type></note>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>1</duration><tie type="stop"/><voice>1</voice><type>eighth</type></note>
      <note dynamics="50"><pitch><step>F</step><alter>1</alter><octave>4</octave></pitch><duration>2</duration><voice>1</voice><type>quarter</type></note>
      <backup><duration>6</duration></backup>
      <note><pitch><step>G</step><octave>3</octave></pitch><duration>4</duration><voice>2</voice><type>half</type></note>
      <note><rest/><duration>2</duration><voice>2</voice><type>quarter</type></note>
    </measure>
    <measure number="2">
      <note><grace/><pitch><step>A</step><octave>4</octave></pitch><voice>1</voice><type>eighth</type></note>
      <direction><direction-type><dynamics><mf/></dynamics></direction-type><sound dynamics="80" damper-pedal="yes"/></direction>
      <note><pitch><step>B</step><alter>-1</alter><octave>3</octave></pitch><duration>6</duration><voice>1</voice><type>half</type><dot/></note>
    </measure>
  </part>
</score-partwise>
"""

"""An MEI score of three bars on two staves: in 3/4, a dotted crotchet, a quaver and a chord over a second layer of a minim
and a rest; a grace note, a triplet of quavers and a minim over a rest of the whole bar; then in 2/4, an editorial
alternative (a minim, or two crotchets) over another rest of the whole bar; and a triplet written apart from its notes
(tupletSpan) and a chord, over a copy of the chord and a minim rest whose performed duration is a crotchet (@dur.ppq of
the stave's 4 pulses to the crotchet)."""
const MEI_TEST_SCORE = """
<?xml version="1.0" encoding="UTF-8"?>
<mei xmlns="http://www.music-encoding.org/ns/mei" meiversion="5.1">
  <meiHead><fileDesc><titleStmt><title>Test Score</title></titleStmt><pubStmt/></fileDesc></meiHead>
  <music><body><mdiv><score>
    <scoreDef meter.count="3" meter.unit="4">
      <staffGrp><staffDef n="1" lines="5" clef.shape="G" clef.line="2"/><staffDef n="2" lines="5" clef.shape="F" clef.line="4" ppq="4"/></staffGrp>
    </scoreDef>
    <section>
      <measure n="1">
        <staff n="1">
          <layer n="1"><note pname="c" oct="4" dur="4" dots="1"/><note pname="d" oct="4" dur="8"/><chord dur="4"><note pname="e" oct="4"/><note pname="g" oct="4"/></chord></layer>
          <layer n="2"><note pname="g" oct="3" dur="2"/><rest dur="4"/></layer>
        </staff>
      </measure>
      <measure n="2">
        <staff n="1"><layer n="1"><note pname="b" oct="4" dur="8" grace="acc"/><tuplet num="3" numbase="2"><beam><note pname="a" oct="4" dur="8"/><note pname="g" oct="4" dur="8"/><note pname="f" oct="4" dur="8" accid="s"/></beam></tuplet><note pname="e" oct="4" dur="2"/></layer></staff>
        <staff n="2"><layer n="1"><mRest/></layer></staff>
      </measure>
      <scoreDef meter.count="2" meter.unit="4"/>
      <measure n="3">
        <staff n="1"><layer n="1"><app><lem><note pname="d" oct="4" dur="2"/></lem><rdg><note pname="d" oct="4" dur="4"/><note pname="c" oct="4" dur="4"/></rdg></app></layer></staff>
        <staff n="2"><layer n="1"><mRest/></layer></staff>
      </measure>
      <measure n="4">
        <staff n="1"><layer n="1"><note xml:id="t1" pname="c" oct="5" dur="8"/><note pname="b" oct="4" dur="8"/><note xml:id="t3" pname="a" oct="4" dur="8"/><chord xml:id="c1" dur="4"><note pname="f" oct="4"/><note pname="a" oct="4"/></chord></layer></staff>
        <staff n="2"><layer n="1"><chord copyof="#c1"/><rest dur="2" dur.ppq="4"/></layer></staff>
        <tupletSpan num="3" numbase="2" startid="#t1" endid="#t3"/>
      </measure>
    </section>
  </score></mdiv></body></music>
</mei>
"""

@testset "Hathor.jl" begin
	@testset "PrIMuS's staves: their names, images and tokens, in the order of their names, and the same again from their index" begin
		folder = staves_folder(3)
		staves = primus_staves(folder)
		fields(s) = (s.id, s.image, s.agnostic, s.semantic)
		@test (isfile(joinpath(folder, "staves.tsv")), fields.(primus_staves(folder)) == fields.(staves)) == (true, true)
		first_stave = staves[1]
		@test (length(staves), [s.id for s in staves], basename(first_stave.image), first_stave.agnostic, first_stave.semantic) ==
			(3, ["000000001-1_1_1", "000000002-1_1_1", "000000003-1_1_1"], "000000001-1_1_1.png",
				["clef.G-L2", "accidental.flat-L3", "note.eighth-L1", "barline-L1"], ["clef-G2", "keySignature-FM", "note-C5_eighth", "barline"])
	end

	@testset "PrIMuS corrected: notes in a beam group drawn without a beam given their duration's shape, and the staves of undrawn key changes left out" begin
		folder = mktempdir()
		staves = ["000000001-1_1_1" => ("clef.G-L2\tnote.beamedRight0-L3\tdot-S3\tnote.beamedBoth0-S3\tfermata.above-S6\tnote.beamedLeft0-L4\t" *
				"gracenote.beamedRight0-L2\tnote.beamedLeft0-L3\trest.quarter-L3\tbarline-L1\t",
				"clef-G2\tnote-B4_half.\tnote-C5_quarter\tnote-D5_double_whole_fermata\tgracenote-G4_whole\tnote-B4_quarter\trest-quarter\tbarline\t"),
			"000100284-1_1_1" => ("clef.G-L2\tnote.half-L3\t", "clef-G2\tkeySignature-DM\tnote-B4_half\t")]
		for (id, (agnostic, semantic)) in staves
			stave = mkpath(joinpath(folder, "package_aa", id))
			write(joinpath(stave, id * ".png"), UInt8[])
			write(joinpath(stave, id * ".agnostic"), agnostic)
			write(joinpath(stave, id * ".semantic"), semantic)
		end
		corrected, published = primus_staves(folder), primus_staves(folder; corrected = false)
		@test ([s.id for s in corrected], corrected[1].agnostic, corrected[1].semantic == published[1].semantic,
				[s.id for s in published], published[1].agnostic[2]) ==
			(["000000001-1_1_1"], ["clef.G-L2", "note.half-L3", "dot-S3", "note.quarter-S3", "fermata.above-S6", "note.double_whole-L4",
					"gracenote.whole-L2", "note.quarter-L3", "rest.quarter-L3", "barline-L1"], true,
				["000000001-1_1_1", "000100284-1_1_1"], "note.beamedRight0-L3")
	end

	@testset "Training lines prepared at once or batch by batch alike, for a new model reading lines 128 pixels high unless told otherwise" begin
		folder, draw = mktempdir(), Xoshiro(1)
		staves = map(1:2) do k
			image = joinpath(folder, "$(k).png")
			Seshat.FileIO.save(image, Seshat.ColorTypes.Gray.(rand(draw, 0:255, 40, 160) ./ 255))
			Stave(string(k), image, ["clef.G-L2", "note.quarter-L$(k)"], ["clef-G2", "note-$("GB"[k])4_quarter"])
		end
		model = stave_model(staves)
		at_once, by_batch = training_lines(model, staves; prepare = :at_once), training_lines(model, staves)
		@test (model.height, sort(filter(!isempty, model.codec)), token_separator(model), stave_model(staves; height = 64).height,
				[line.image for line in at_once] == [Seshat.line_pixels(line) for line in by_batch], [line.text for line in by_batch]) ==
			(128, ["clef.G-L2", "note.quarter-L1", "note.quarter-L2"], " ", 64, true, ["clef.G-L2 note.quarter-L1", "clef.G-L2 note.quarter-L2"])
		@test_throws ArgumentError training_lines(model, staves; prepare = :lazy)
	end

	@testset "A stave's text: its tokens separated by spaces, in either encoding" begin
		stave = Stave("a", "a.png", ["clef.G-L2", "note.eighth-L4"], ["clef-G2", "note-Bb4_eighth"])
		@test (stave_text(stave), stave_text(stave, :semantic)) == ("clef.G-L2 note.eighth-L4", "clef-G2 note-Bb4_eighth")
		@test_throws ArgumentError stave_text(stave, :mei)
	end

	@testset "The semantic encoding from the agnostic one: clef, key and time signatures, accidentals to the bar line, dots, a pause, a tie, a multi-bar rest and a clef in the middle of the stave" begin
		agnostic = split("clef.G-L2 accidental.flat-L3 digit.3-L4 digit.4-L2 note.quarter-L3 accidental.natural-L3 note.eighth-L3 " *
			"note.eighth-L3 dot-S3 barline-L1 fermata.above-S6 rest.half-L3 note.beamedRight2-S3 note.beamedLeft2-L4 slur.start-L4 " *
			"barline-L1 slur.end-L4 note.half-L4 digit.1-S5 digit.2-S5 multirest-L3 barline-L1 clef.F-L4 note.quarter-L4 " *
			"gracenote.eighth-S4 note.whole-L3")
		@test semantic_tokens(agnostic) == split("clef-G2 keySignature-FM timeSignature-3/4 note-Bb4_quarter note-B4_eighth " *
			"note-B4_eighth. barline rest-half_fermata note-C5_sixteenth note-D5_sixteenth tie barline note-D5_half multirest-12 " *
			"barline clef-F4 note-F3_quarter gracenote-G3_eighth note-D3_whole")
	end

	@testset "Staves split at random: three sets that cover them once, the same for the same seed" begin
		staves = [Stave(string(k), "", String[], String[]) for k in 1:100]
		sets = split_staves(staves; validation = 0.1, test = 0.2, seed = 7)
		ids = [s.id for set in sets for s in set]
		@test (length.(values(sets)), sort(ids; by = s -> parse(Int, s)) == string.(1:100),
				split_staves(staves; validation = 0.1, test = 0.2, seed = 7) == sets,
				split_staves(staves; validation = 0.1, test = 0.2, seed = 8) == sets) ==
			((70, 10, 20), true, true, false)
		@test_throws ArgumentError split_staves(staves; validation = 0.5, test = 0.5)
	end

	@testset "A MusicXML score as MIDI: tied notes as one, a chord and a second voice, the grace note and the rest left out, the velocities of the dynamics, the channel, program and pedal of the part, and the title, metre, key and tempo" begin
		folder = mktempdir()
		write(joinpath(folder, "score.musicxml"), MIDI_TEST_SCORE)
		writeMIDIFile(joinpath(folder, "score.mid"), music_xml_midi(joinpath(folder, "score.musicxml")))
		midi = readMIDIFile(joinpath(folder, "score.mid"))
		meta(e) = e isa MIDI.TrackNameEvent ? ("name", e.text) : e isa MIDI.TimeSignatureEvent ? ("time", e.numerator, e.denominator) :
			e isa MIDI.KeySignatureEvent ? ("key", e.semitones, e.scale) : e isa MIDI.SetTempoEvent ? ("tempo", e.tempo) :
			e isa MIDI.ProgramChangeEvent ? ("program", e.program, Int(e.status & 0x0f)) :
			e isa MIDI.ControlChangeEvent ? ("control", e.controller, e.value, Int(e.status & 0x0f)) : nothing
		described(track) = Set(filter(!isnothing, meta.(track.events)))
		# The note, its velocity, start and length in ticks (960 to the crotchet) and channel; the tied D4 is one crotchet
		@test ((midi.format, midi.tpq, length(midi.tracks)), described.(midi.tracks),
				[(Int(n.pitch), Int(n.velocity), Int(n.position), Int(n.duration), Int(n.channel)) for n in getnotes(midi.tracks[2], midi.tpq)]) ==
			((1, 960, 2), [Set([("name", "Test Score"), ("time", 3, 4), ("key", 255, 0), ("tempo", 666667)]), Set([("name", "Piano"), ("program", 0, 2), ("control", 64, 127, 2)])],
				[(60, 90, 0, 960, 2), (64, 90, 0, 960, 2), (55, 90, 0, 1920, 2), (62, 90, 960, 960, 2), (66, 45, 1920, 960, 2), (58, 72, 2880, 2880, 2)])
	end

	@testset "An MEI score in time: a dotted note, a chord, a second layer, a grace note, a triplet, rests of whole bars in 3/4 and in 2/4, the readings of an alternative together, a triplet written apart, a copied chord and a performed duration" begin
		path = joinpath(mktempdir(), "score.mei")
		write(path, MEI_TEST_SCORE)
		timeline = mei_timeline(path)
		@test collect(zip(timeline.measure, timeline.staff, timeline.layer, timeline.kind, timeline.onset, timeline.duration)) == [
			("1", "1", "1", "note", 0 // 1, 3 // 2), ("1", "1", "1", "note", 3 // 2, 1 // 2), ("1", "1", "1", "chord", 2 // 1, 1 // 1),
			("1", "1", "1", "note", 2 // 1, 1 // 1), ("1", "1", "1", "note", 2 // 1, 1 // 1), ("1", "1", "2", "note", 0 // 1, 2 // 1), ("1", "1", "2", "rest", 2 // 1, 1 // 1),
			("2", "1", "1", "note", 3 // 1, 0 // 1), ("2", "1", "1", "note", 3 // 1, 1 // 3), ("2", "1", "1", "note", 10 // 3, 1 // 3), ("2", "1", "1", "note", 11 // 3, 1 // 3),
			("2", "1", "1", "note", 4 // 1, 2 // 1), ("2", "2", "1", "mRest", 3 // 1, 3 // 1),
			("3", "1", "1", "note", 6 // 1, 2 // 1), ("3", "1", "1", "note", 6 // 1, 1 // 1), ("3", "1", "1", "note", 7 // 1, 1 // 1), ("3", "2", "1", "mRest", 6 // 1, 2 // 1),
			("4", "1", "1", "note", 8 // 1, 1 // 3), ("4", "1", "1", "note", 25 // 3, 1 // 3), ("4", "1", "1", "note", 26 // 3, 1 // 3), ("4", "1", "1", "chord", 9 // 1, 1 // 1),
			("4", "1", "1", "note", 9 // 1, 1 // 1), ("4", "1", "1", "note", 9 // 1, 1 // 1), ("4", "2", "1", "chord", 8 // 1, 1 // 1), ("4", "2", "1", "rest", 9 // 1, 1 // 1)]
	end
end
