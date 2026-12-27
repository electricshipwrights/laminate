import Foundation
import LamCore

/// The agent-facing guide that a `.lamp` plugin ships as `guide.md`.
///
/// A guide is written next to the solver it documents (`<name>.guide.md` beside `<name>.lay`) and travels inside the
/// compiled bundle, so what an agent reads always describes the kernels that are actually loaded. `describe_solver`
/// and the `studio://guides/<bundle>` resource serve it in preference to the built-in `StageSolverGuides.allGuides`
/// table, which remains only as a fallback for plugins built before guides shipped with them.
///
/// The file is Markdown with optional front matter:
///
///     ---
///     title: Hull Hydrostatics, Equilibrium and Stability
///     category: Hydrodynamics & Potential Flow
///     summary: One sentence saying what the plugin computes and when to pick it.
///     ---
///
/// Without front matter the title is the first `# ` heading and the summary is the first paragraph after it.
public struct StagePluginGuide: Sendable {
    /// Name of the guide inside a `.lamp` bundle.
    public static let fileName = "guide.md"
    /// Suffix of a guide beside its `.lay` source: `hydrostatics.lay` pairs with `hydrostatics.guide.md`.
    public static let sourceSuffix = ".guide.md"
    /// Guides are prose for an agent's context window. Anything larger than this is not a guide.
    public static let maxBytes = 512 * 1024
    static let maxSummaryCharacters = 240

    public let bundle: String
    public let title: String
    public let category: String?
    public let summary: String
    /// The guide body, without front matter.
    public let markdown: String
    public let path: String

    public var resourceURI: String { "studio://guides/\(bundle)" }

    /// The catalog entry: everything except the body.
    public func toSummaryDictionary() -> [String: Any] {
        var d: [String: Any] = [
            "bundle": bundle,
            "title": title,
            "summary": summary,
            "source": "plugin",
            "resourceUri": resourceURI,
        ]
        if let category { d["category"] = category }
        return d
    }

    /// Reads `guide.md` from a loaded plugin's directory. Returns nil when the plugin ships no usable guide.
    public static func load(bundle: String, pluginDirectory: String?) -> StagePluginGuide? {
        guard let pluginDirectory, !pluginDirectory.isEmpty else { return nil }
        let url = URL(fileURLWithPath: pluginDirectory).appendingPathComponent(fileName)
        guard let data = try? Data(contentsOf: url), !data.isEmpty, data.count <= maxBytes,
              let text = String(data: data, encoding: .utf8) else {
            return nil
        }
        let guide = parse(text, bundle: bundle, path: url.path)
        return guide.markdown.isEmpty ? nil : guide
    }

    public static func parse(_ text: String, bundle: String, path: String) -> StagePluginGuide {
        var normalized = text.replacingOccurrences(of: "\r\n", with: "\n")
        // A UTF-8 byte order mark would hide the opening `---` of the front matter
        if normalized.unicodeScalars.first == "\u{FEFF}" { normalized.unicodeScalars.removeFirst() }
        let (meta, body) = splitFrontMatter(normalized)
        let markdown = body.trimmingCharacters(in: .whitespacesAndNewlines)
        let title = meta["title"].flatMap(nonEmpty) ?? firstHeading(in: markdown) ?? bundle
        let summary = meta["summary"].flatMap(nonEmpty) ?? firstParagraph(in: markdown) ?? ""
        return StagePluginGuide(
            bundle: bundle,
            title: title,
            category: meta["category"].flatMap(nonEmpty),
            summary: summary,
            markdown: markdown,
            path: path
        )
    }

    /// Copies `<stem>.guide.md` from beside a `.lay` source into a freshly compiled plugin directory as `guide.md`,
    /// mirroring what laminate-physics' Bazel `lam_corpus` rule does. Returns whether a guide was copied.
    @discardableResult
    static func copySourceGuide(besideLay layPath: String, intoPlugin pluginDir: URL, isReadable: (String) -> Bool) -> Bool {
        let lay = URL(fileURLWithPath: layPath)
        guard lay.pathExtension == "lay" else { return false }
        let source = lay.deletingPathExtension().path + sourceSuffix
        let fm = FileManager.default
        guard fm.fileExists(atPath: source), isReadable(source) else { return false }
        let dest = pluginDir.appendingPathComponent(fileName)
        try? fm.removeItem(at: dest)
        return (try? fm.copyItem(atPath: source, toPath: dest.path)) != nil
    }

    // MARK: - Parsing

    private static func nonEmpty(_ s: String) -> String? {
        let t = s.trimmingCharacters(in: .whitespaces)
        return t.isEmpty ? nil : t
    }

    /// Splits `---` delimited `key: value` front matter from the body. Text without front matter is all body.
    private static func splitFrontMatter(_ text: String) -> ([String: String], String) {
        let lines = text.components(separatedBy: "\n")
        guard let first = lines.first, first.trimmingCharacters(in: .whitespaces) == "---",
              let end = lines.dropFirst().firstIndex(where: { $0.trimmingCharacters(in: .whitespaces) == "---" }) else {
            return ([:], text)
        }
        var meta: [String: String] = [:]
        for line in lines[1..<end] {
            guard let colon = line.firstIndex(of: ":") else { continue }
            let key = line[..<colon].trimmingCharacters(in: .whitespaces).lowercased()
            var value = line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
            if value.count >= 2, let q = value.first, q == "\"" || q == "'", value.last == q {
                value = String(value.dropFirst().dropLast())
                // Only a double-quoted value has escapes: `\"` and `\\`
                if q == "\"" {
                    value = value.replacingOccurrences(of: #"\\(["\\])"#, with: "$1", options: .regularExpression)
                }
            }
            if !key.isEmpty { meta[key] = value }
        }
        return (meta, lines[(end + 1)...].joined(separator: "\n"))
    }

    private static func firstHeading(in markdown: String) -> String? {
        var inFence = false
        for line in markdown.components(separatedBy: "\n") {
            if line.trimmingCharacters(in: .whitespaces).hasPrefix("```") {
                inFence.toggle()
                continue
            }
            if !inFence, line.hasPrefix("# ") {
                return nonEmpty(String(line.dropFirst(2)))
            }
        }
        return nil
    }

    /// The first prose paragraph: skips headings, tables, lists and code fences.
    private static func firstParagraph(in markdown: String) -> String? {
        var paragraph: [String] = []
        var inFence = false
        for raw in markdown.components(separatedBy: "\n") {
            let line = raw.trimmingCharacters(in: .whitespaces)
            if line.hasPrefix("```") {
                inFence.toggle()
                if !paragraph.isEmpty { break }
                continue
            }
            if inFence { continue }
            let isProse = !line.isEmpty && !line.hasPrefix("#") && !line.hasPrefix("|") && !line.hasPrefix("- ")
                && !line.hasPrefix("* ") && !line.hasPrefix(">")
            if isProse {
                paragraph.append(line)
            } else if !paragraph.isEmpty {
                break
            }
        }
        guard !paragraph.isEmpty else { return nil }
        let joined = paragraph.joined(separator: " ")
        if joined.count <= maxSummaryCharacters { return joined }
        return String(joined.prefix(maxSummaryCharacters - 1)).trimmingCharacters(in: .whitespaces) + "…"
    }
}

// MARK: - Guides of the plugins loaded in this Stage

public extension StageController {
    /// The guide shipped by a loaded plugin, read fresh from its bundle directory.
    func pluginGuide(forBundle name: String) -> StagePluginGuide? {
        guard let bundle = loader.bundle(named: name) else { return nil }
        return StagePluginGuide.load(bundle: bundle.name, pluginDirectory: bundle.sourceDirectory)
    }

    /// Guides of every loaded plugin that ships one, sorted by bundle name.
    func loadedPluginGuides() -> [StagePluginGuide] {
        StageSolverGuides.pluginGuides(loader: loader)
    }

    /// `resources/list` for this Stage: the static resources plus one guide per loaded plugin.
    func guideResources() -> [[String: Any]] {
        StageSolverGuides.mcpResources(pluginGuides: loadedPluginGuides())
    }

    /// `resources/read` for `studio://guides/*`: a loaded plugin's own guide wins over the built-in table.
    func guideResourceText(uri: String) -> String? {
        StageSolverGuides.readGuideResource(uri: uri) { self.pluginGuide(forBundle: $0) }
    }
}
