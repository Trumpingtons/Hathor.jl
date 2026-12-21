# Hathor's readings engraved by Verovio, through Verovio.jl: loaded by Julia when both Hathor and Verovio.jl are, so that
# Hathor alone does not need Verovio's library. The docstrings of engrave and kern_mei are in src/engrave.jl.
module HathorVerovioExt

using Hathor: Hathor, kern_document
using Hathor.EzXML: EzXML
using Verovio: Toolkit, load_data!, page_count, render_svg, render_mei

# A score in XML (MusicXML or MEI) as it is, which Verovio tells apart; anything else taken for a reading in **kern
reading_text(reading::AbstractString) = startswith(lstrip(reading), '<') ? String(reading) : kern_document(reading)
reading_text(document::EzXML.Document) = string(document)

function Hathor.engrave(reading::Union{AbstractString, EzXML.Document}; options...)
	tk = load_data!(Toolkit(; options...), reading_text(reading))
	[render_svg(tk, page) for page in 1:page_count(tk)]
end

Hathor.kern_mei(reading::AbstractString; options...) = render_mei(load_data!(Toolkit(; options...), kern_document(reading)))

end
