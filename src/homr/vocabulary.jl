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
