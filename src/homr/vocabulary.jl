# License: AGPL-3.0, with the homr app permission.
#
# Part of Hathor's port of homr (github.com/liebharc/homr), Copyright the homr contributors, licensed under the GNU
# Affero General Public License, version 3, with the homr app permission (LICENSE_EXCEPTION.md of homr). The files of
# src/homr are this port and keep that licence; the rest of Hathor is MIT and only calls them. Uses homr
# (https://github.com/liebharc/homr), licensed under AGPL-3.0.
#
# The six vocabularies of homr's Transformer, as homr/transformer/vocabulary.py builds them at the commit 59b18cc: a
# symbol of a stave is one token of each, its rhythm (what the symbol is: a note of a duration, a rest, a bar line, a
# clef...), its pitch, its lift (its accidental), its articulations, its slurs and beams, and its position (on the
# upper or the lower stave of a great stave).

const HOMR_NONOTE = "."   # no value: the symbol is not a note
const HOMR_EMPTY = "_"    # a note without this decoration

const HOMR_DYNAMICS = ["pppp", "ppp", "pp", "p", "mp", "mf", "f", "ff", "fff", "sfz", "sffz", "fp", "sf", "fz", "rf", "rfz",
	"sfp", "empty"]
const HOMR_DYNAMICS_MODIFIER = ["piu", "dolce", "poco", "espress", "subito", "atempo", "leggiero", "pocopiu", "sempre"]

"""The rhythms: 285 tokens, `PAD`, `BOS` and `EOS` first."""
function homr_rhythms()
	r = ["PAD", "BOS", "EOS", "chord", "barline", "doublebarline", "bolddoublebarline", "repeatStart", "repeatEnd",
		"repeatEndStart", "voltaStart", "voltaStop", "voltaDiscontinue"]
	append!(r, ["clef_F$(c)" for c in 3:5])
	append!(r, ["clef_C$(c)" for c in 1:5])
	append!(r, ["clef_G$(c)" for c in 1:2])
	push!(r, "clef_TAB5")
	append!(r, ["keySignature_$(c)" for c in -7:7])
	append!(r, ["timeSignature/$(c)" for c in (1, 2, 3, 4, 6, 8, 12, 16, 32, 48)])
	append!(r, ["rest_$(c)m" for c in 2:10])
	# the durations of **kern (https://www.humdrum.org/rep/kern/), as Python's itertools.product orders them
	kern = ["$(d)$(g)$(dot)" for d in (0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 32, 64, 128) for g in ("", "G") for dot in ("", ".", "..")]
	irregular = (7, 11, 13, 18, 20, 21, 22, 24, 26, 28, 30, 34, 36, 40, 48, 56, 96)   # durations of tuplets
	append!(r, ["note_$(d)" for d in kern])
	append!(r, ["note_$(d)" for d in irregular])
	append!(r, ["rest_$(d)" for d in kern])
	append!(r, ["rest_$(d)" for d in irregular])
	append!(r, ["dynamic_$(d)" for d in HOMR_DYNAMICS])
	append!(r, ["clef_G2_8vb", "clef_G2_8va", "clef_F4_8vb", "clef_F4_8va", "octaveShift_8va", "octaveShift_8vb", "octaveShiftStop"])
	r
end

"""The pitches: 72 tokens, from B9 down to C0 after `.` and `_`."""
homr_pitches() = vcat([HOMR_NONOTE, HOMR_EMPTY], reverse(["$(n)$(o)" for o in 0:9 for n in ("C", "D", "E", "F", "G", "A", "B")]))

"""The lifts, the accidentals: 7 tokens."""
homr_lifts() = [HOMR_NONOTE, HOMR_EMPTY, "#", "##", "N", "b", "bb"]

"""The positions: 5 tokens; a note of the lower stave of a great stave is `lower`."""
homr_positions() = [HOMR_NONOTE, "upper", "upper2", "lower", "lower2"]

"""The articulations: 96 tokens, each one or more joined by `_`."""
function homr_articulations()
	lieder = ["accent", "accent_accentStrong", "accent_arpeggiate", "accent_arpeggiate_fermata", "accent_arpeggiate_staccato",
		"accent_arpeggiate_tenuto", "accent_breathMark", "accent_breathMark_fermata", "accent_fermata", "accent_fermata_tremolo",
		"accent_staccatissimo", "accent_staccato", "accent_staccato_tenuto", "accent_staccato_tremolo", "accent_staccato_trill",
		"accent_tenuto", "accent_tremolo", "accent_trill", "accentStrong", "accentStrong_arpeggiate",
		"accentStrong_arpeggiate_fermata", "accentStrong_arpeggiate_staccato", "accentStrong_arpeggiate_tenuto",
		"accentStrong_breathMark", "accentStrong_breathMark_fermata", "accentStrong_fermata", "accentStrong_fermata_tremolo",
		"accentStrong_staccatissimo", "accentStrong_staccato", "accentStrong_staccato_tenuto", "accentStrong_staccato_tremolo",
		"accentStrong_staccato_trill", "accentStrong_tenuto", "accentStrong_tremolo", "accentStrong_trill", "arpeggiate",
		"arpeggiate_breathMark", "arpeggiate_fermata", "arpeggiate_fermata_staccato", "arpeggiate_fermata_tenuto",
		"arpeggiate_staccatissimo", "arpeggiate_staccatissimo_staccato", "arpeggiate_staccato", "arpeggiate_staccato_tenuto",
		"arpeggiate_tenuto", "arpeggiate_tremolo", "arpeggiate_trill", "breathMark", "breathMark_fermata",
		"breathMark_fermata_tenuto", "breathMark_staccato", "breathMark_tenuto", "breathMark_tremolo", "breathMark_trill",
		"fermata", "fermata_staccato", "fermata_tenuto", "fermata_tremolo", "fermata_trill", "fermata_turn", "mordent",
		"staccatissimo", "staccatissimo_staccato", "staccatissimo_staccato_tenuto", "staccatissimo_staccato_tenuto_trill",
		"staccatissimo_tenuto", "staccato", "staccato_tenuto", "staccato_tremolo", "staccato_trill", "staccato_turn", "tenuto",
		"tenuto_tremolo", "tenuto_trill", "tremolo", "trill", "trill_turn", "turn"]
	vcat([HOMR_NONOTE, HOMR_EMPTY], lieder, ["dynamic_$(d)" for d in HOMR_DYNAMICS_MODIFIER],
		["accent_accentStrong_tremolo", "accent_arpeggiate_staccatissimo", "accent_fermata_trill", "fermata_mordent_staccato_trill",
			"fermata_staccatissimo", "mordent_staccato", "mordent_trill"])
end

"""The slurs and beams: 17 tokens."""
function homr_slurs()
	slurs = ["slurStart_slurStop", "slurStart", "slurStop"]
	s = vcat([HOMR_NONOTE, HOMR_EMPTY], slurs)
	for beam in ("beamStart", "beamContinue", "beamStop")
		push!(s, beam)
		append!(s, ["$(beam)_$(x)" for x in slurs])
	end
	s
end

# --- The symbols of a voice ----------------------------------------------------------------------------------------

"""
A symbol as homr's steps after the Transformer hold it (`EncodedSymbol`): its six tokens, the point of its stave's
image its attention looked at (x, y, in pixels from 0; nothing when it has none) and its place on the photograph
(nothing for a `chord` and for a symbol without a point). Symbols the Transformer does not write, such as `chord`,
`newline` or `measureRest`, are made with `HomrToken(rhythm; ...)`.
"""
struct HomrToken
	rhythm::String
	pitch::String
	lift::String
	articulation::String
	slur::String
	position::String
	point::Union{Nothing, NTuple{2, Float64}}
	place::Union{Nothing, NTuple{2, Float64}}
end

HomrToken(rhythm::AbstractString; pitch::AbstractString = HOMR_NONOTE, lift::AbstractString = HOMR_NONOTE,
	articulation::AbstractString = HOMR_NONOTE, slur::AbstractString = HOMR_NONOTE, position::AbstractString = HOMR_NONOTE,
	point = nothing, place = nothing) = HomrToken(rhythm, pitch, lift, articulation, slur, position, point, place)

"""The symbol `t` with the fields given changed."""
homr_with(t::HomrToken; rhythm = t.rhythm, pitch = t.pitch, lift = t.lift, articulation = t.articulation, slur = t.slur,
	position = t.position, point = t.point, place = t.place) = HomrToken(rhythm, pitch, lift, articulation, slur, position, point, place)

Base.show(io::IO, t::HomrToken) = print(io, join((t.rhythm, t.pitch, t.lift, t.articulation, t.slur, t.position), ' '))

"""Whether a symbol is a note or a rest, `measureRest` not counted (`rhythm.startswith(("note", "rest"))`)."""
homr_is_note_or_rest(rhythm::AbstractString) = startswith(rhythm, "note") || startswith(rhythm, "rest")

"""`is_lower_position`: whether a symbol is on the lower stave of a grand staff."""
homr_is_lower(position::AbstractString) = startswith(position, "lower")

"""`to_upper_position`: the symbol moved to the upper stave of a grand staff."""
homr_to_upper(t::HomrToken) = homr_is_lower(t.position) ? homr_with(t; position = replace(t.position, "lower" => "upper")) : t

"""
`SymbolDuration`: the duration of a note or a rest, as a fraction of a whole note: its plain value (`base`), its dots,
the tuplet it is in (`actual` notes in the time of `normal`, 1 in 1 when it is in none) and the plain **kern value it
is written as.
"""
struct HomrDuration
	base::Rational{Int}
	dots::Int
	actual::Int
	normal::Int
	fraction::Rational{Int}
	kern::Int
end

function HomrDuration(base::Rational{Int}, dots::Int, actual::Int, normal::Int, kern::Int)
	ratio = actual // normal
	duration, add = base, base / 2
	for _ in 1:dots
		duration += add
		add /= 2
	end
	ratio == 1 || (duration /= ratio)
	HomrDuration(base, dots, numerator(ratio), denominator(ratio), duration, kern)
end

"""
`kern_to_symbol_duration`: the duration of a **kern value, such as `8.` or `12`: a whole measure for a multi-measure rest
(`2m`) and for `0`, nothing for a grace note (`G`), and a tuplet for a value that is not a power of two (`12`, an
eighth of a triplet).
"""
function homr_kern_duration(kern::AbstractString)
	endswith(kern, "m") && return HomrDuration(1 // 1, 0, 1, 1, 4)
	digits = match(r"^\d*", kern).match
	base = isempty(digits) ? 4 : parse(Int, digits)
	dots = count(==('.'), kern[ncodeunits(digits) + 1:end])
	occursin('G', kern) && return HomrDuration(0 // 1, dots, 1, 1, base)
	base == 0 && return HomrDuration(1 // 1, dots, 1, 1, base)
	ispow2(base) && return HomrDuration(1 // base, dots, 1, 1, base)
	normal = prevpow(2, base)
	HomrDuration(1 // normal, dots, base, normal, normal)
end

"""`get_duration`: the duration of a note or a rest; nothing (0) for any other symbol."""
homr_duration(t::HomrToken) = homr_is_note_or_rest(t.rhythm) ? homr_kern_duration(split(t.rhythm, '_')[2]) :
	HomrDuration(0 // 1, 0, 1, 1, 1)

"""
`remove_tuplet`: a note or rest of a tuplet as the plain note it stands for (`note_12` an eighth, `note_10` a
sixteenth); any other symbol, and a multi-measure rest, as it is.
"""
function homr_remove_tuplet(t::HomrToken)
	m = match(r"^(note|rest)_(\d+)(.*)$", t.rhythm)
	(m === nothing || m[3] == "m") && return t
	d = parse(Int, m[2])
	d = d % 3 == 0 ? d ÷ 3 * 2 : d % 5 == 0 ? d ÷ 5 * 4 : d % 7 == 0 ? d ÷ 7 * 4 : return t
	homr_with(t; rhythm = "$(m[1])_$(d)$(m[3])")
end
