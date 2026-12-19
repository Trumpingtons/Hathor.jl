# A MusicXML file checked against the MusicXML 4.0 schema (XSD) of the W3C Music Notation Community Group, with
# Seshat's `validate_xml`: the schema and the two it imports (xml.xsd and xlink.xsd) downloaded from the W3C's
# repository of MusicXML at its tag v4.0, each checked by its SHA-256, the imports pointed to the local copies.

const MUSIC_XML_SCHEMA_ADDRESS = "https://raw.githubusercontent.com/w3c/musicxml/v4.0/schema"

"""The files of the MusicXML 4.0 schema and their SHA-256."""
const MUSIC_XML_SCHEMA_FILES = (
	"musicxml.xsd" => "bfe37ed25a9ec00e6f2591d53df260b84efe12aed209ba3ac0a76f9287665a99",
	"xlink.xsd" => "6e601f8eeb41618b50e4c7f944dff754e57ea43b602755470dda24c9c2f6df92",
	"xml.xsd" => "616a3077df5cfc954ac74a75abe9697b95eef7a85dbe09367d995a483e840eb5")

# Where musicxml.xsd finds the schemas it imports, and the local copies they are pointed to
const MUSIC_XML_SCHEMA_IMPORTS = (
	"schemaLocation=\"http://www.musicxml.org/xsd/xml.xsd\"" => "schemaLocation=\"xml.xsd\"",
	"schemaLocation=\"http://www.musicxml.org/xsd/xlink.xsd\"" => "schemaLocation=\"xlink.xsd\"")

"""
	download_music_xml_schema(; folder = joinpath(models_folder(), "musicxml-4.0")) -> path

The MusicXML 4.0 schema, downloaded the first time into `folder` with the two schemas it imports, from the W3C's
repository of MusicXML (github.com/w3c/musicxml, tag v4.0), each checked by its SHA-256; its imports point to the
local copies, so that it is read without the network. The path of `musicxml.xsd`.
"""
function download_music_xml_schema(; folder::AbstractString = joinpath(models_folder(), "musicxml-4.0"))
	mkpath(folder)
	for (name, sha256) in MUSIC_XML_SCHEMA_FILES
		path = joinpath(folder, name)
		isfile(path) && continue
		bytes = take!(Downloads.download("$(MUSIC_XML_SCHEMA_ADDRESS)/$(name)", IOBuffer();
			headers = ["User-Agent" => "Hathor.jl (https://github.com/Trumpingtons/Hathor.jl)"]))
		bytes2hex(SHA.sha256(bytes)) == sha256 || error("$(name) downloaded with a SHA-256 other than $(sha256).")
		text = String(bytes)
		if name == "musicxml.xsd"
			all(((from, _),) -> occursin(from, text), MUSIC_XML_SCHEMA_IMPORTS) ||
				error("musicxml.xsd does not import xml.xsd and xlink.xsd from where Hathor expects.")
			text = replace(text, MUSIC_XML_SCHEMA_IMPORTS...)
		end
		write(path, text)
	end
	joinpath(folder, "musicxml.xsd")
end

"""
	validate_music_xml(path; schema = download_music_xml_schema()) -> Vector{Seshat.XMLSchemaError}

The places where the MusicXML file `path` (uncompressed, `.musicxml` or `.xml`) breaks the MusicXML 4.0 schema, each
with its line and libxml2's message, as Seshat's `validate_xml` finds them: none when the file is valid. The schema is
downloaded the first time ([`download_music_xml_schema`](@ref)).
"""
validate_music_xml(path::AbstractString; schema::AbstractString = download_music_xml_schema()) = Seshat.validate_xml(path, schema)
