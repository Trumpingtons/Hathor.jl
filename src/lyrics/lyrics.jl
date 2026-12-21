# The lyric step: a page read by a reader of music, the lines of text around its staves found and read by a reader of
# text, the lyric rules applied, and the syllables written into the page's MusicXML. Hathor's own code, under the MIT
# licence of Hathor.

"""
	LyricsReading

The lyrics of a page: the `page` read by the reader of music, the lines of text read around its staves (`lines`), the
`syllables` of the lyrics, each with its stave, verse and note, and the `rules` that made them.
"""
struct LyricsReading
	page::NotedPage
	lines::Vector{ReadBand}
	syllables::Vector{Syllable}
	rules::LyricRules
end

Base.show(io::IO, r::LyricsReading) = print(io, "LyricsReading(", repr(basename(r.page.image)), ", ", length(r.syllables),
	" syllables, ", count(s -> s.note != 0, r.syllables), " on notes)")

"""
	read_lyrics(image; notes = nothing, lines = StaveBandFinder(), text = nothing, languages = "eng",
		rules = LyricRules(), lexicon = :model) -> LyricsReading

The lyrics of the page at `image`, in four parts each of which can be replaced: its notes and staves read by the reader
of music `notes` ([`read_notes`](@ref)), by default a new [`HomrNoteReader`](@ref); the lines of text around its staves found by `lines` ([`find_text_lines`](@ref));
those lines read by `text`, any reader of text of Seshat, by default Tesseract's models of tessdata_best for
`languages` (`"deu"`, `"ita+lat"`, [`load_tesseract`](@ref)), with `lexicon` ([`read_bands`](@ref)); and the lyric
`rules` ([`LyricRules`](@ref)), which cut the lines into syllables, by the hyphenation patterns of `languages` when
it has them, and tie them to notes. `notes` may be a
[`NotedPage`](@ref) already read. [`lyrics_music_xml`](@ref) writes the syllables into the page's MusicXML.
"""
function read_lyrics(image::AbstractString; notes = nothing, lines::LineFinder = StaveBandFinder(), text = nothing,
		languages::AbstractString = "eng", rules::LyricRules = LyricRules(), lexicon = :model)
	page = notes isa NotedPage ? notes : read_notes(notes === nothing ? HomrNoteReader() : notes, image)
	bytes = read_image(image)
	bands = find_text_lines(lines, bytes, page)
	reader = text === nothing ? load_tesseract(languages) : text
	read = read_bands(reader, bytes, bands; lexicon)
	state = apply_lyric_rules(rules, page, read; languages)
	LyricsReading(page, read, state.syllables, rules)
end

# The elements a <lyric> comes before in a <note> of MusicXML 4.0
const AFTER_LYRIC = ("play", "listen")

"""
	lyrics_music_xml(reading::LyricsReading) -> String

The page's MusicXML with its lyrics: a `<lyric>` in the note of each syllable tied to a note, numbered by its verse,
with its `<syllabic>` and `<text>`, and an `<extend/>` for a syllable with an extender, put after the note's
notations and before any `<play>` or `<listen>`, as MusicXML 4.0 orders them; the notes in the order of their verses.
"""
function lyrics_music_xml(reading::LyricsReading)
	doc = EzXML.parsexml(reading.page.music_xml)
	elements = Dict{String, Vector{EzXML.Node}}()
	for part in element_children(EzXML.root(doc), "part")
		elements[part["id"]] = [note for measure in element_children(part, "measure") for note in element_children(measure, "note")]
	end
	for s in sort(filter(s -> s.note != 0, reading.syllables); by = s -> s.verse)
		n = reading.page.notes[s.note]
		element = elements[n.part][n.index]
		lyric = EzXML.ElementNode("lyric")
		lyric["number"] = string(s.verse)
		EzXML.addelement!(lyric, "syllabic", string(s.syllabic))
		EzXML.addelement!(lyric, "text", s.text)
		s.extender && EzXML.addelement!(lyric, "extend")
		later = [c for c in EzXML.eachelement(element) if EzXML.nodename(c) in AFTER_LYRIC]
		isempty(later) ? EzXML.link!(element, lyric) : EzXML.linkprev!(first(later), lyric)
	end
	string(doc)
end

"""
	write_lyrics_music_xml(path, reading::LyricsReading) -> String

The page's MusicXML with its lyrics ([`lyrics_music_xml`](@ref)) written to `path`, which is returned.
"""
function write_lyrics_music_xml(path::AbstractString, reading::LyricsReading)
	write(path, lyrics_music_xml(reading))
	path
end
