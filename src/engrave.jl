# Readings engraved by Verovio. Hathor's models write **kern (SMT, Jazzmus, Transcoda) or MusicXML (Zeus, through
# lmx_music_xml, and homr); Verovio.jl reads both, and MEI, and draws them as SVG. kern_document, here, makes a reading
# in **kern one Humdrum document Verovio reads; engrave and kern_mei are written in the extension HathorVerovioExt
# (ext/HathorVerovioExt.jl), which Julia loads with Verovio.jl, so that Hathor alone does not need Verovio's library.

# The interpretations of **kern that stay in force until changed: clef, key signature, key and metre (not *MM, a tempo)
const KERN_STATE = (r"^\*clef", r"^\*k\[", r"^\*[A-Ga-g][#-]*:", r"^\*M\d", r"^\*met\(")

kern_state(token::AbstractString) = findfirst(pattern -> occursin(pattern, token), KERN_STATE)

"""
	kern_document(reading) -> String

A reading in `**kern`, as Hathor's models write it, made one Humdrum document that Verovio reads:

- spines named `**ekern_1.0`, `**ekern` or `**bekern` (as SMT writes them) are named `**kern`;
- a reading without its line of spine names (as Transcoda writes it) is given one, `**kern` for each spine of its
  first line;
- readings joined into one, as [`read_lead_sheet`](@ref) joins its staves, are made one document: the spine names and
  the last line of each reading after the first are left out, and a line `!!linebreak` is made `!!linebreak:original`,
  which Verovio takes for the end of a system (its option `breaks = "encoded"` keeps it). The clef, key signature, key
  and metre with which a reading after the first opens are left out where they repeat those in force, as a stave of a
  lead sheet restates them, which Verovio would take for changes and mark at the end of the system before. The
  readings must have as many spines where they meet; an `ArgumentError` says when they do not;
- the document ends with a line of `*-`, one for each spine, in place of a last line the model wrote wrongly (Jazzmus
  may end a stave with `*-` and `*b:none`) or did not write.

Every other line is kept as the model wrote it.
"""
function kern_document(reading::AbstractString)
	fields(line) = count(==('\t'), line) + 1
	lines = String[]
	# the spines of the last line kept, 0 before the music
	spines = 0
	# for each spine, the clef, key signature, key and metre in force, by kind (KERN_STATE): kept for each number of
	# spines, so that a line of more fields, which a model may write by mistake, does not lose them
	states = Dict{Int, Vector{Dict{Int, String}}}()
	# the opening interpretations of a reading joined to those before it
	opening = false
	for line in split(reading, '\n')
		line = rstrip(line, '\r')
		isempty(line) && continue
		if startswith(line, "!!")
			push!(lines, startswith(line, "!!linebreak") ? "!!linebreak:original" : line)
		elseif startswith(line, "**")
			if spines == 0
				names = (startswith(name, "**ekern") || startswith(name, "**bekern") ? "**kern" : name for name in split(line, '\t'))
				push!(lines, join(names, '\t'))
				spines = fields(line)
			elseif fields(line) != spines
				throw(ArgumentError("a reading of $(fields(line)) spines follows one of $spines, and Humdrum cannot join them: engrave them one by one"))
			else
				opening = true
			end
		elseif startswith(line, "*-")
			# the end of a reading: written once, at the end of the document
			continue
		else
			spines == 0 && push!(lines, join(fill("**kern", fields(line)), '\t'))
			in_force = get!(() -> [Dict{Int, String}() for _ in 1:fields(line)], states, fields(line))
			if startswith(line, '*')
				tokens = split(line, '\t')
				if opening
					repeated(i, token) = (kind = kern_state(token)) !== nothing && get(in_force[i], kind, "") == token
					tokens = [repeated(i, token) ? "*" : token for (i, token) in enumerate(tokens)]
					all(==("*"), tokens) && continue
				end
				for (i, token) in enumerate(tokens)
					kind = kern_state(token)
					kind === nothing || (in_force[i][kind] = token)
				end
				line = join(tokens, '\t')
			else
				opening = false
			end
			push!(lines, line)
			spines = fields(line)
		end
	end
	spines == 0 && throw(ArgumentError("the reading holds no music"))
	push!(lines, join(fill("*-", spines), '\t'))
	join(lines, '\n') * "\n"
end

"""
	engrave(reading; options...) -> Vector{String}

The pages of a reading as Verovio engraves them, each the text of an SVG image. `reading` is a reading in `**kern`
(as SMT, Jazzmus and Transcoda write it, made one document by [`kern_document`](@ref)), or a score in MusicXML or MEI,
as text or as a document (as [`lmx_music_xml`](@ref) and [`homr_music_xml`](@ref) write it). `options` are Verovio's,
such as `pageWidth`, `scale`, or `breaks = "encoded"`, which keeps the systems of a lead sheet as
[`read_lead_sheet`](@ref) read them.

Needs Verovio.jl: `using Verovio` loads it, with Hathor's extension that engraves.

```julia
using Hathor, Verovio
model = load_transcoda(:transcoda_59m_zeroshot_v1)
tokens, text = read_score(model, "page.png")
pages = engrave(text; adjustPageHeight = true, footer = "none")
write("page.svg", first(pages))
```
"""
function engrave end

"""
	kern_mei(reading; options...) -> String

A reading in `**kern`, made one document by [`kern_document`](@ref), as Verovio writes it in MEI, which
[`mei_timeline`](@ref) reads. `options` are Verovio's.

Needs Verovio.jl: `using Verovio` loads it, with Hathor's extension that engraves.
"""
function kern_mei end

function __init__()
	# engrave or kern_mei called without Verovio.jl: say how to load it
	Base.Experimental.register_error_hint(MethodError) do io, exception, argtypes, kwargs
		if exception.f in (engrave, kern_mei) && Base.get_extension(@__MODULE__, :HathorVerovioExt) === nothing
			print(io, "\n", nameof(exception.f), " needs Verovio.jl: `using Verovio` loads it.")
		end
	end
end
