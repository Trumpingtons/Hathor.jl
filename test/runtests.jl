# Tests of Hathor.jl on staves written here, in the layout and encodings of PrIMuS: PrIMuS itself, which states no
# licence, is not redistributed, and Hathor is checked on it by a local run.
using Hathor, MIDI, Random, Seshat, Test, Verovio
import EzXML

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

"""A module of PyTorch as a PyTorch file holds it when the whole model is saved: its class, called with no arguments, and its state."""
torch_module(mod, name, state) = Seshat.PickleObject(Seshat.PickleGlobal(mod, name), (), Dict{Any, Any}(state...))

"""PyTorch's `Conv2d` of `inputs` to `outputs` channels by a 1 by 1 kernel at `stride`, its weights all 0 and its `bias`."""
zero_conv(inputs, outputs, stride, bias) = torch_module("torch.nn.modules.conv", "Conv2d", ["_parameters" => Dict{Any, Any}(
	"weight" => Seshat.Tensor([outputs, inputs, 1, 1], zeros(Float32, outputs * inputs)),
	"bias" => bias === nothing ? nothing : Seshat.Tensor([outputs], bias)), "stride" => (stride, stride), "padding" => (0, 0),
	"dilation" => (1, 1), "groups" => 1])

"""
A detector as Ultralytics saves one, on pages read at 64 pixels: a convolution of stride 32 whose normalisation (a
scale of 0, a shift of 1) gives 1 in each of its 4 channels everywhere, then a head (`Detect`) whose box gives each
place the distance 1 (bin 1 of 0 to 15) to each side of its box, in cells of 32 pixels, and whose classes `staff` and
`text` the scores 2 and -1.
"""
function small_detector(path)
	bins = fill(-1000f0, 64)
	bins[2:16:end] .= 0
	norm = torch_module("torch.nn.modules.batchnorm", "BatchNorm2d", ["_parameters" => Dict{Any, Any}(
		"weight" => Seshat.Tensor([4], zeros(Float32, 4)), "bias" => Seshat.Tensor([4], ones(Float32, 4))),
		"_buffers" => Dict{Any, Any}("running_mean" => Seshat.Tensor([4], zeros(Float32, 4)), "running_var" => Seshat.Tensor([4], ones(Float32, 4))),
		"eps" => 0.001])
	conv = torch_module("ultralytics.nn.modules.conv", "Conv", ["_modules" => Dict{Any, Any}("conv" => zero_conv(3, 4, 32, nothing), "bn" => norm,
		"act" => torch_module("torch.nn.modules.linear", "Identity", ["_modules" => Dict{Any, Any}()])), "f" => -1, "i" => 0])
	list(kind, items...) = torch_module("torch.nn.modules.container", kind, ["_modules" => Dict{Any, Any}(string(k - 1) => m for (k, m) in enumerate(items))])
	dfl = torch_module("ultralytics.nn.modules.block", "DFL", ["_modules" => Dict{Any, Any}("conv" => torch_module("torch.nn.modules.conv", "Conv2d",
		["_parameters" => Dict{Any, Any}("weight" => Seshat.Tensor([1, 16, 1, 1], Float32.(0:15)), "bias" => nothing)]))])
	head = torch_module("ultralytics.nn.modules.head", "Detect", ["_modules" => Dict{Any, Any}(
		"cv2" => list("ModuleList", list("Sequential", zero_conv(4, 64, 1, bins))),
		"cv3" => list("ModuleList", list("Sequential", zero_conv(4, 2, 1, Float32[2, -1]))), "dfl" => dfl),
		"reg_max" => 16, "nc" => 2, "stride" => Seshat.Tensor([1], Float32[32]), "end2end" => false, "f" => Any[0], "i" => 1])
	model = torch_module("ultralytics.nn.tasks", "DetectionModel", ["_modules" => Dict{Any, Any}("model" => list("Sequential", conv, head)),
		"names" => Dict{Any, Any}(0 => "staff", 1 => "text"), "stride" => Seshat.Tensor([1], Float32[32])])
	Seshat.save_pytorch_object(path, Dict{Any, Any}("model" => model, "ema" => nothing, "train_args" => Dict{Any, Any}("imgsz" => 64)))
end

# A piano part of two bars in 3/4 and G major: a dotted crotchet tied to a quaver, a grace note with a slash, a chord on
# the lower stave and a time it leaves silent (a forward); then a triplet of quavers with a staccato, a minim rest, a
# second voice of a natural written out on the upper stave, a fermata and a final double bar
const KERN_TEST_SCORE = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>6</divisions><key><fifths>1</fifths></key><time><beats>3</beats><beat-type>4</beat-type></time>
        <staves>2</staves><clef number="1"><sign>G</sign><line>2</line></clef><clef number="2"><sign>F</sign><line>4</line></clef></attributes>
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>9</duration><tie type="start"/><voice>1</voice><type>quarter</type><dot/><staff>1</staff></note>
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>3</duration><tie type="stop"/><voice>1</voice><type>eighth</type><staff>1</staff></note>
      <note><grace slash="yes"/><pitch><step>E</step><octave>5</octave></pitch><voice>1</voice><type>16th</type><staff>1</staff></note>
      <note><pitch><step>F</step><alter>1</alter><octave>5</octave></pitch><duration>6</duration><voice>1</voice><type>quarter</type><staff>1</staff></note>
      <backup><duration>18</duration></backup>
      <note><pitch><step>G</step><octave>3</octave></pitch><duration>12</duration><voice>5</voice><type>half</type><staff>2</staff></note>
      <note><chord/><pitch><step>B</step><octave>3</octave></pitch><duration>12</duration><voice>5</voice><type>half</type><staff>2</staff></note>
      <forward><duration>6</duration><voice>5</voice><staff>2</staff></forward>
    </measure>
    <measure number="2">
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice><type>eighth</type><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification><staff>1</staff><beam number="1">begin</beam></note>
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice><type>eighth</type><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification><staff>1</staff><beam number="1">continue</beam><notations><articulations><staccato/></articulations></notations></note>
      <note><pitch><step>E</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice><type>eighth</type><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification><staff>1</staff><beam number="1">end</beam></note>
      <note><rest/><duration>12</duration><voice>1</voice><type>half</type><staff>1</staff></note>
      <backup><duration>18</duration></backup>
      <note><pitch><step>F</step><octave>4</octave></pitch><duration>18</duration><voice>2</voice><type>half</type><dot/><accidental>natural</accidental><staff>1</staff></note>
      <backup><duration>18</duration></backup>
      <note><pitch><step>G</step><octave>2</octave></pitch><duration>18</duration><voice>5</voice><type>half</type><dot/><staff>2</staff><notations><fermata/></notations></note>
      <barline location="right"><bar-style>light-heavy</bar-style></barline>
    </measure>
  </part>
</score-partwise>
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
	@testset "A MusicXML score in **kern: the lower stave on the left, a tie, a grace note, a chord, a silent time as a hidden rest, a triplet, a staccato, a second voice in a sub-spine of its own, a natural written out, a fermata and a final double bar" begin
		path = joinpath(mktempdir(), "score.musicxml")
		write(path, KERN_TEST_SCORE)
		@test split(music_xml_kern(path), '\n') == [
			"**kern\t**kern", "*part1\t*part1", "*staff2\t*staff1", "*clefF4\t*clefG2", "*k[f#]\t*k[f#]", "*M3/4\t*M3/4",
			"2G 2B\t[4.dd", ".\t8dd]", ".\t16eeq", "4ryy\t4ff#",
			"=2\t=2", "*\t*^", "2.GG;\t12ccL\t2.fn", ".\t12dd'\t.", ".\t12eeJ\t.", ".\t2r\t.",
			"==\t==\t==", "*-\t*-\t*-", ""]
	end

	@testset "Readings in **kern made one Humdrum document: spine names given to a reading without them, a last line of *- for each spine, SMT's spine names, the staves of a lead sheet joined at a line break without restating what is in force" begin
		@test kern_document("*clefG2\t*clefF4\n4c\t4C\n=\t=\n") == "**kern\t**kern\n*clefG2\t*clefF4\n4c\t4C\n=\t=\n*-\t*-\n"
		# the second stave restates its clef, left out, and changes its metre, kept
		staves = "**ekern_1.0\t**mxhm\n*clefG2\t*\n*M4/4\t*\n1c\tC\n*-\t*b:none\n!!linebreak\n**kern\t**mxhm\n*clefG2\t*\n*M3/4\t*\n2.d\tD:min\n*-\t*-\n"
		@test split(kern_document(staves), '\n') == ["**kern\t**mxhm", "*clefG2\t*", "*M4/4\t*", "1c\tC", "!!linebreak:original", "*M3/4\t*", "2.d\tD:min", "*-\t*-", ""]
		# a line of three fields in a reading of two, written by mistake, does not lose the clef in force
		@test split(kern_document("**kern\t**mxhm\n*clefG2\t*\n2c\tC\t.\n2e\t.\n*-\t*-\n!!linebreak\n**kern\t**mxhm\n*clefG2\t*\n1d\tD\n*-\t*-\n"), '\n') ==
			["**kern\t**mxhm", "*clefG2\t*", "2c\tC\t.", "2e\t.", "!!linebreak:original", "1d\tD", "*-\t*-", ""]
		@test_throws ArgumentError kern_document("**kern\n4c\n*-\n!!linebreak\n**kern\t**kern\n4c\t4e\n*-\t*-\n")
		@test_throws ArgumentError kern_document("!!linebreak\n")
	end
	@testset "Readings engraved by Verovio: a scale in **kern as Transcoda writes it, in MEI and as SVG, and a MusicXML score" begin
		# two bars of 4/4 in crotchets, from middle C (c) to the C above it (cc)
		scale = "*clefG2\n*M4/4\n4c\n4d\n4e\n4f\n=\n4g\n4a\n4b\n4cc\n==\n"
		mei = Hathor.EzXML.parsexml(kern_mei(scale))
		timeline = mei_timeline(mei, "scale")
		@test timeline.kind == fill("note", 8)
		@test timeline.onset == 0:7
		@test timeline.duration == fill(1, 8)
		notes = findall("//*[local-name()='note']", mei)
		@test [note["pname"] * note["oct"] for note in notes] == ["c4", "d4", "e4", "f4", "g4", "a4", "b4", "c5"]
		pages = engrave(scale)
		@test length(pages) == 1 && startswith(pages[1], "<svg")
		@test startswith(only(engrave(Hathor.EzXML.parsexml(KERN_TEST_SCORE))), "<svg")
	end
	@testset "A YOLO detector of Ultralytics, read from the file it saves: the page scaled and padded, the boxes of its places, the overlapping ones of a class removed, and their corners on the page" begin
		detector = load_yolo(small_detector(joinpath(mktempdir(), "detector.pt")))
		# a page of 128 by 64 pixels is read at 64 by 32 (half its size, a multiple of 32 already): two places of 32
		# pixels, their centres (16, 16) and (48, 16), each with a box of 64 by 64 around it, (-16, -16) to (48, 48) and
		# (16, -16) to (80, 48), which overlap by 2,048 of 6,144 pixels, a third; on the page, twice as large, (-32, -32)
		# to (96, 96) and (32, -32) to (160, 96), kept within its 128 by 64 pixels. The score 2 is a confidence of
		# 1 / (1 + e^-2) = 0.880797; with an overlap of 0.3 the second box is removed
		page = zeros(UInt8, 3, 128, 64)
		boxes = detect_regions(detector, page)
		fewer = detect_regions(detector, page; overlap = 0.3)
		summary(b) = (b.class, round(Float64(b.confidence); digits = 6), b.left, b.top, b.right, b.bottom)
		@test (detector.names, detector.size, summary.(boxes), summary.(fewer)) ==
			(["staff", "text"], 64, [("staff", 0.880797, 0, 0, 96, 64), ("staff", 0.880797, 32, 0, 128, 64)], [("staff", 0.880797, 0, 0, 96, 64)])
	end
	@testset "The first SMT's systems: stretched to 256 pixels high if lower and narrowed to 3056 wide if wider, the other side kept, and read at their size otherwise" begin
		empty = Hathor.SMTNorm(Float32[], Float32[], 0f0)
		none = Matrix{Float32}(undef, 0, 0)
		model = Hathor.SMTModel(none, Float32[], empty, Hathor.ConvNeXtStage[], none, Hathor.SMTDecoderLayer[], none, Float32[],
			String[], 1, 2, 4, 256, 3056, 1281, 1.0, 0, 256, false, true, Pair{String, String}[], "systems")
		# grey 51 is 51 / 255 = 0.2 wherever the image is stretched
		low = Hathor.smt_image(model, fill(UInt8(51), 1, 600, 128))
		wide = Hathor.smt_image(model, fill(UInt8(51), 1, 4000, 300))
		@test (size(low), extrema(low), size(wide), size(Hathor.smt_image(model, fill(UInt8(51), 1, 600, 300)))) ==
			((600, 256), (0.2f0, 0.2f0), (3056, 300), (600, 300))
	end
	@testset "Transcoda's parts: a page scaled to 1050 pixels wide and padded or cut to 1485 high, a block of the ConvNeXt V2 with its global response normalisation, the rotary positions and the repetition penalty" begin
		norm = Hathor.SMTNorm(Float32[1, 1], Float32[0, 0], 1f-6)
		empty = Hathor.SMTNorm(Float32[], Float32[], 0f0)
		none = Matrix{Float32}(undef, 0, 0)
		model = Hathor.TranscodaModel(none, Float32[], empty, Hathor.ConvNeXtV2Stage[], none, Float32[], none, Float32[], none,
			Hathor.TranscodaLayer[], empty, none, Float32[], String[], 1, 2, 8, Float32[], 1050, 1485, "parts")
		# a grey page of 2100 by 100 pixels of 51: 1050 by 50, each value (51 / 255 - 0.5) / 0.5 = -0.6 in each band, and
		# white rows, 1, below it; a page of 525 by 1000 is 1050 by 2000, cut to 1485
		wide = Hathor.transcoda_image(model, fill(UInt8(51), 1, 2100, 100))
		tall = Hathor.transcoda_image(model, fill(UInt8(51), 3, 525, 1000))
		r(x) = round.(extrema(x); digits = 6)
		@test (size(wide), r(wide[:, :, 1:50]), r(wide[:, :, 51:end]), size(tall), r(tall)) ==
			((3, 1050, 1485), (-0.6f0, -0.6f0), (1f0, 1f0), (3, 1050, 1485), (-0.6f0, -0.6f0))
		# a block of two channels on two pixels, (1, 3) and (2, 2): the convolution leaves them, the normalisation makes
		# them (-1, 1) / √(1 + 10⁻⁶) and (0, 0), the first linear layer keeps them as the first two of eight hidden channels,
		# GELU makes the first (-0.158655, 0.841344); their norms over the page, 0.158655 and 0.841344, divided by their mean
		# over the eight channels, 0.125, scale them by 2.269233 and 7.730703, to (-0.360026, 6.504182); the second linear
		# layer adds them for the first channel and takes the first from the second for the second, with biases 0.5 and
		# -0.5: (1 + 6.644156, 3 + 6.364208) and (2.5, 1.5)
		centre = zeros(Float32, 7, 7, 2)
		centre[4, 4, :] .= 1
		expand = zeros(Float32, 8, 2)
		expand[1, 1] = expand[2, 2] = 1
		contract = zeros(Float32, 2, 8)
		contract[1, 1:2] .= 1
		contract[2, 1:2] .= (-1, 1)
		block = Hathor.ConvNeXtV2Block(centre, zeros(Float32, 2), norm, expand, zeros(Float32, 8), ones(Float32, 8), zeros(Float32, 8), contract, Float32[0.5, -0.5])
		x = Hathor.block!(reshape(Float32[1, 3, 2, 2], 2, 2, 1), block)
		@test round.(vec(x); digits = 4) == Float32[7.6442, 9.3642, 2.5, 1.5]
		# two heads of four numbers at position 1, turned by 1 and 0.01 radians, pair by pair: (1, 0) to (cos 1, sin 1)
		# and (0, 1) to (-sin 0.01, cos 0.01)
		turned = Hathor.rotate!(Float32[1, 0, 0, 1, 1, 0, 0, 1], 1, 2, Float32[1, 0.01])
		@test round.(turned; digits = 6) == repeat(Float32[0.540302, 0.841471, -0.01, 0.99995], 2)
		# the scores of the tokens 0 and 1 (the second written twice), 2 divided by 1.1 and -2 multiplied by it
		@test Hathor.penalise!(Float32[2, -2, 1, 0.5], [0, 1, 1], 1.1f0) ≈ Float32[1.818182, -2.2, 1, 0.5]
	end

	@testset "Zeus's parts and its LMX in MusicXML: a resampling by the widened triangle, TensorFlow's padding, alterations from the key and from a natural, divisions, and rests of whole bars with and without a time signature" begin
		# 4 values into 2: the triangle widened to 2, centred at 1 and at 3; weights 0.75, 0.75, 0.25 of 1.75
		@test Hathor.zeus_resampling(4, 2) ≈ Float32[3/7 3/7 1/7 0; 0 1/7 3/7 3/7]
		@test (Hathor.zeus_padding(5, 2), Hathor.zeus_padding(4, 2), Hathor.zeus_padding(4, 1)) == ((1, 1), (0, 1), (1, 1))
		texts(d, path) = [Hathor.EzXML.nodecontent(n) for n in findall(path, Hathor.EzXML.root(d))]
		# G major in 3/4: F sharp from the key, F natural, the natural carried to the next F; a dotted quaver and a
		# semiquaver make the divisions 4; the next bar a rest of 3 crotchets
		d = lmx_music_xml("measure key:fifths:1 time beats:3 beat-type:4 clef:G2 F4 quarter F4 quarter natural F4 eighth dot C5 16th measure rest rest:measure")
		@test (texts(d, "//divisions"), texts(d, "//note/duration"), texts(d, "//note/pitch/alter"), length(findall("//note/pitch", Hathor.EzXML.root(d)))) ==
			(["4"], ["4", "4", "3", "1", "12"], ["1"], 4)
		# no time signature: the rest of the whole bar as long as the backup after it, a minim
		d = lmx_music_xml("measure clef:G2 rest rest:measure backup half C4 voice:2 half")
		@test (texts(d, "//divisions"), texts(d, "//duration")) == (["1"], ["2", "2", "2"])
	end

	@testset "The Ricordi classifiers' parts: PyTorch's max pooling with its size rounded up, a grey PNG of 16 bits read as Pillow reads it, a blob of one grey normalised, and the confidence of two probabilities" begin
		# 6 by 6, x[i, j] = i + 6(j - 1), by windows of 3 at stride 2: rounded down, the windows from 1 and 3; rounded up,
		# also the window from 5, half in the padding, whose largest is 6 along each side
		x = reshape(Float32.(1:36), 6, 6, 1, 1)
		@test (vec(Hathor.torch_maxpool(x, 3, 2, 0)), vec(Hathor.torch_maxpool(x, 3, 2, 0; ceil_mode = true))) ==
			(Float32[15, 17, 27, 29], Float32[15, 17, 18, 27, 29, 30, 33, 35, 36])
		# values 0, 200, 255, 256 and 65535 of 16 bits: Pillow keeps the first three and makes the others 255
		path = joinpath(mktempdir(), "blob.png")
		Seshat.FileIO.save(path, reshape(Seshat.ColorTypes.Gray.(reinterpret.(Seshat.FixedPointNumbers.N0f16, UInt16[0, 200, 255, 256, 65535])), 1, 5))
		@test vec(Hathor.ricordi_bytes(path)) == UInt8[0, 200, 255, 255, 255]
		# a blob all of grey 100 stays 100 when scaled, blurred and contrasted: (100 / 255 - 0.485) / 0.229, and so on
		@test round.(Hathor.ricordi_image(fill(0x64, 1, 7, 5))[1, 1, :, 1]; digits = 4) == Float32[-0.4054, -0.285, -0.0615]
		# outputs 0 and log 3: probabilities 1/4 and 3/4, whose entropy is 0.811278 of log 2
		model = RicordiClassifier(_ -> Float32[0, log(3)], RICORDI_CLASSES[:binary], :binary, :test)
		class, p, confidence = classify_blob(model, fill(0x64, 1, 7, 5))
		@test (class, round.(p; digits = 6), round(confidence; digits = 6)) == ("relevant", Float32[0.25, 0.75], 0.188722f0)
	end

	@testset "A page cut into blobs for the Ricordi classifiers: Theano's pooling a pixel earlier, the windows of the staff-line removal, a blob found by differences of Gaussians, the overlap of two disks, and a blob cut and stretched" begin
		# 4 by 4, x[i, j] = i + 4(j - 1): each window covers a pixel and the one before, zero before the first:
		# rows {1} and {2, 3}, columns {1} and {2, 3}, so 1, 3, 1 + 8 and 3 + 8
		@test vec(Hathor.theano_maxpool(reshape(Float32.(1:16), 4, 4, 1, 1))) == Float32[1, 3, 9, 11]
		# across 600 pixels, windows at 0 and 256, and the last moved back to end at 599 - 1: from 1, 1, 257 and 344
		@test (Hathor.staff_lines_windows(600), Hathor.staff_lines_windows(512)) == ([1, 257, 344], [1, 257])
		# one bright pixel: σ 1, 1.6, 2.56 and 4.096 for σ from 1 to 3; the difference at the pixel largest for the first
		# two, (0.159155 - 0.062170) / 0.6 = 0.1616, above 0.1, and nowhere else the largest of its neighbours above it
		dot = zeros(101, 101)
		dot[51, 51] = 1
		@test Hathor.gaussian_blobs(dot; min_sigma = 1, max_sigma = 3, threshold = 0.1) == [(51.0, 51.0, 1.0)]
		# two disks of radius 1, their centres 1 apart: (2 acos(1/2) - √3/2) / π of either; one inside the other, all
		@test round(Hathor.disk_overlap(1.0, 1.0, 1.0); digits = 6) == 0.391002
		@test Hathor.blob_overlap((5.0, 5.0, 2.0), (5.0, 6.0, 1.0)) == 1.0
		# σ 10 at (5, 5) of a page of 30: rows and columns 5 - 10 to 5 + 9, within the page, 1 to 14; its darkest pixel
		# 0, the others 100 and 200 made 32768 and 65535 of 16 bits, 255 as Pillow reads them
		page = fill(0x64, 30, 30)
		page[3, 4] = 0x00
		page[7, 7] = 0xc8
		blob = Hathor.ricordi_cut(page, (5.0, 5.0, 10.0))
		@test (blob.box, size(blob.image), count(==(0x00), blob.image), all(v -> v in (0x00, 0xff), blob.image)) == ((1, 1, 14, 14), (1, 14, 14), 1, true)
	end
	@testset "The lyric step: the notes of a MusicXML score placed by its comments, two sequences matched in order, notes placed on the heads of their stave, a line cut into syllables with its verse and extender, syllables tied to notes by their places and by their order, and a lyric written into its note" begin
		score = """<?xml version="1.0" encoding="UTF-8"?>
		<score-partwise version="4.0"><part-list><score-part id="P1"><part-name>Voice</part-name></score-part></part-list>
		<part id="P1"><measure number="1"><attributes><divisions>2</divisions></attributes>
		<note><pitch><step>C</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice><type>quarter</type><notations><slur type="start"/></notations><!-- imgpos: 100, 50 --></note>
		<note><pitch><step>D</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice><type>quarter</type><notations><slur type="stop"/></notations></note>
		<note><grace/><pitch><step>E</step><octave>5</octave></pitch><voice>1</voice><type>eighth</type></note>
		<note><pitch><step>F</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>half</type><tie type="start"/></note>
		<note><chord/><pitch><step>A</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>half</type></note>
		</measure><measure number="2"><print new-system="yes"/>
		<note><pitch><step>F</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>half</type><tie type="stop"/></note>
		<note><rest/><duration>4</duration><voice>1</voice><type>half</type></note>
		<backup><duration>8</duration></backup>
		<note><pitch><step>G</step><octave>4</octave></pitch><duration>8</duration><voice>2</voice><type>whole</type><!-- imgpos: 400.5, 60 --></note>
		</measure></part></score-partwise>"""
		notes = music_xml_page_notes(score)
		# onsets in divisions (2 a crotchet): C at 0, D at 2, the grace note and F at 4 and A with F; in the second
		# measure F at 0, the rest at 4, and voice 2 back at 0; D under the slur C began, the second F the end of a tie
		@test [(n.index, n.measure, n.system, n.voice, n.onset, n.rest, n.chord, n.grace, n.tied, n.slurred) for n in notes] == [
			(1, 1, 1, "1", 0, false, false, false, false, false), (2, 1, 1, "1", 2, false, false, false, false, true),
			(3, 1, 1, "1", 4, false, false, true, false, false), (4, 1, 1, "1", 4, false, false, false, false, false),
			(5, 1, 1, "1", 4, false, true, false, false, false), (6, 2, 2, "1", 0, false, false, false, true, false),
			(7, 2, 2, "1", 4, true, false, false, false, false), (8, 2, 2, "2", 0, false, false, false, false, false)]
		@test (notes[1].x, notes[1].y, isnan(notes[2].x), notes[8].x, notes[8].y) == (100.0, 50.0, true, 400.5, 60.0)

		# 1, 5 and 9 against 1.2, 3, 5.1 and 9.3, a skip costing 2: 0.2 + 0.1 + 0.3 + 2 for 3 left over; 50 too far from 1
		@test monotone_match(3, 4, (i, j) -> abs([1, 5, 9][i] - [1.2, 3, 5.1, 9.3][j]), 2.0) == [1, 3, 4]
		@test monotone_match(2, 1, (i, j) -> abs([1, 50][i] - 1.0), 2.0) == [1, 0]

		# three crotchets the reader placed at 130, 110 and 300, the first two swapped; heads at 100, 200 and 300, a
		# unit of 20: in order, 1.5 + 4.5 + 0 units, against 20 for leaving a column and a head out
		crotchet(i, onset, x) = PageNote(i, "P1", 1, 1, 1, "1", onset, false, false, false, false, false, x, 0.0)
		placed = place_on_heads([crotchet(1, 0, 130.0), crotchet(2, 2, 110.0), crotchet(3, 4, 300.0)],
			[(100.0, 10.0), (200.0, 12.0), (300.0, 11.0)], 20.0)
		@test [(n.x, n.y) for n in placed] == [(100.0, 10.0), (200.0, 12.0), (300.0, 11.0)]

		# "1. Wun - der-schö nen _ |", character k from 10k to 10k + 8: verse 1, Wun joined to der by the hyphen standing
		# alone, schö ending the word, nen alone with an extender, and the bar line, without a letter, left out
		text = ["1", ".", " ", "W", "u", "n", " ", "-", " ", "d", "e", "r", "-", "s", "c", "h", "ö", " ", "n", "e", "n", " ", "_", " ", "|"]
		k = length(text)
		band = TextBand("b", 0, 200, 300, 230, 1, 0)
		line = ReadBand(band, join(text), text, Float64.(10 .* (1:k)), Float64.(10 .* (1:k) .+ 8), fill(0.9, k), fill(true, k))
		empty_page = NotedPage("", "", PageStave[], PageNote[])
		state = cut_syllables!(LyricState(empty_page, [line]), LyricRules().parameters)
		@test [(s.text, s.syllabic, s.extender) for s in state.syllables] ==
			[("Wun", :begin, false), ("der", :middle, false), ("schö", :end, false), ("nen", :single, true)]
		@test (state.verse, state.syllables[1].left, state.syllables[1].right) == ([1], 40.0, 68.0)

		# notes at 100, 200, 300 (under a slur) and 400 on a stave of unit 20, syllables centred at 105, 250 and 395:
		# 250 is 2.5 units from both 200 and 300, and the slur adds 1 to 300; without places, the notes in order, the
		# slurred one skipped
		stave = PageStave(1, "P1", 1, 100.0, 180.0, 0.0, 1000.0, 20.0)
		quarter(i, x, slurred) = PageNote(i, "P1", 1, 1, 1, "1", 2(i - 1), false, false, false, false, slurred, x, 150.0)
		syllable(text, x) = Syllable(text, :single, false, 1, 1, x - 5, x + 5, 0.9, 1, 0)
		for xs in ([100.0, 200.0, 300.0, 400.0], fill(NaN, 4))
			page = NotedPage("", "", [stave], [quarter(i, xs[i], i == 3) for i in 1:4])
			state = LyricState(page, [line], [syllable("a", 105.0), syllable("b", 250.0), syllable("c", 395.0)], [true], [1], [1])
			@test [s.note for s in tie_syllables!(state, LyricRules().parameters).syllables] == [1, 2, 4]
		end

		# words cut by their vowels, as a German or Italian score prints them under the notes; "ch" never cut, "gr" an
		# onset, and the comma of "Herzen," staying with its last syllable
		parameters = LyricRules().parameters
		@test [hyphenate(w, parameters) for w in ("schönen", "Knospen", "sprangen", "Herzen,", "Lachen", "Allegro")] ==
			[["schö", "nen"], ["Knos", "pen"], ["spran", "gen"], ["Her", "zen,"], ["La", "chen"], ["Al", "le", "gro"]]
		# Liang's patterns of the TeXbook (Appendix H) cut "hyphenation" into hy-phen-ation
		patterns = tempname()
		write(patterns, join(["hy3ph", "he2n", "hena4", "hen5at", "1na", "n2at", "1tio", "2io", "o2n"], "\n"))
		@test hyphenate("hyphenation", merge(parameters, Dict("hyphenation_patterns" => patterns))) == ["hy", "phen", "ation"]
		# patterns cutting before b and between n and d: A-ben-d, its last piece without a vowel joined to the one before
		write(patterns, "1b\nn1d")
		@test hyphenate("Abend", merge(parameters, Dict("hyphenation_patterns" => patterns))) == ["A", "bend"]
		rm(patterns)
		# Latin text cut by the patterns of liturgical Latin Hathor holds, every vowel of a hiatus its own syllable, as the
		# books of chant print them; German, which has none, by its vowels
		latin = merge(parameters, Dict("languages" => "ita+lat"))
		@test ([hyphenate(w, latin) for w in ("Kyrie", "eleison", "Gloria", "Spiritui")], hyphenate("Gloria", merge(parameters, Dict("languages" => "deu")))) ==
			([["Ky", "ri", "e"], ["e", "le", "i", "son"], ["Glo", "ri", "a"], ["Spi", "ri", "tu", "i"]], ["Glo", "ria"])

		# "schönen" printed whole from 180 to 320 and tied to the note at 300, the note at 200 left free under it: cut into
		# schö (its 4 of 7 characters, 180 to 260) on the note at 200 and nen on the note at 300; not when the note at 200
		# is under a slur, a melisma of "Im"
		split = map((false, true)) do slurred
			page = NotedPage("", "", [stave], [quarter(i, 100.0i, i == 2 && slurred) for i in 1:3])
			state = LyricState(page, [line], [Syllable("Im", :single, false, 1, 1, 90.0, 110.0, 0.9, 1, 1),
				Syllable("schönen", :single, false, 1, 1, 180.0, 320.0, 0.9, 1, 3)], [true], [1], [1])
			[(s.text, s.syllabic, s.note, s.left, s.right) for s in split_words!(state, parameters).syllables]
		end
		@test split == ([("Im", :single, 1, 90.0, 110.0), ("schö", :begin, 2, 180.0, 260.0), ("nen", :end, 3, 260.0, 320.0)],
			[("Im", :single, 1, 90.0, 110.0), ("schönen", :single, 3, 180.0, 320.0)])

		# a lyric of verse 2 with its extender put after the note's notations and before its <play>
		one = """<?xml version="1.0" encoding="UTF-8"?>
		<score-partwise version="4.0"><part-list><score-part id="P1"><part-name>Voice</part-name></score-part></part-list>
		<part id="P1"><measure number="1"><note><pitch><step>C</step><octave>5</octave></pitch><duration>1</duration><type>quarter</type><notations><fermata/></notations><play/></note></measure></part></score-partwise>"""
		page = NotedPage("", one, [stave], music_xml_page_notes(one))
		written = EzXML.parsexml(lyrics_music_xml(LyricsReading(page, ReadBand[], [Syllable("la", :single, true, 2, 1, 0.0, 1.0, 0.9, 1, 1)], LyricRules())))
		note = findfirst("//note", written)
		lyric = findfirst("lyric", note)
		@test ([EzXML.nodename(c) for c in EzXML.eachelement(note)], lyric["number"], [EzXML.nodename(c) => EzXML.nodecontent(c) for c in EzXML.eachelement(lyric)]) ==
			(["pitch", "duration", "type", "notations", "lyric", "play"], "2", ["syllabic" => "single", "text" => "la", "extend" => ""])
	end
end
