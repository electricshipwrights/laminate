import Foundation
import LamCore

// MARK: - Resolving tool `path` arguments against files opened in the Stage Hub

/// Agents usually learn about a file from the user ("the hull", "kcs.stl") rather than from a path, and the
/// file the user means is the one they opened in the Hub. These helpers let every input `path` argument name
/// an opened file by `id` or file name, and make path failures point back at the opened-file list instead of
/// leaving the agent to search the filesystem.
extension StageController {
    /// True when `ref` is a bare name or id rather than a location (no directory component).
    static func isBareFileReference(_ ref: String) -> Bool {
        !ref.isEmpty && !ref.contains("/")
    }

    /// Opened files that `ref` could name. Tiers are tried in order and the first tier with any hit wins:
    /// opened-file `id`, exact file name, then file name with its extension(s) dropped
    /// (`hull` → `hull.stl`, `kcs` or `kcs.sdf` → `kcs.sdf.json`). Matching is case-insensitive.
    func openedFiles(matchingBareReference ref: String) -> [StageOpenedFile] {
        let key = ref.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard Self.isBareFileReference(key) else { return [] }
        let opened = listOpenedFiles()

        let byId = opened.filter { $0.id.lowercased() == key }
        if !byId.isEmpty { return byId }
        let byName = opened.filter { $0.name.lowercased() == key }
        if !byName.isEmpty { return byName }
        // An artifact row is named after the file it was made from (`hull.step → SDF brick`), so the short
        // form of a file's name means the file. An artifact is named in full, or by id.
        return opened.filter { !$0.isDerived && $0.name.lowercased().hasPrefix(key + ".") }
    }

    /// The single opened file that the bare reference `ref` names, or `nil` when `ref` is a real path or
    /// matches nothing. Throws when the reference is ambiguous so the agent picks one explicitly.
    func openedFile(referencedBy ref: String) throws -> StageOpenedFile? {
        let hits = openedFiles(matchingBareReference: ref)
        if hits.count > 1 {
            let list = hits.map { Self.describeOpenedFile($0) }.joined(separator: "; ")
            throw LamHostError.invalidRequest(
                "'\(ref)' matches \(hits.count) files opened in the Stage Hub: \(list). Pass one file's `id` or full `path`."
            )
        }
        return hits.first
    }

    /// Resolves an input `path` tool argument.
    ///
    /// A bare name or id that matches a file opened in the Hub resolves to that file, ahead of any same-named
    /// file relative to the process working directory. Anything else must be an approved path. With
    /// `mustExist`, a path that is approved but missing fails here, so the error can carry the opened-file hint.
    func resolveInputPath(_ raw: String, mustExist: Bool = true) throws -> String {
        let ref = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if let opened = try openedFile(referencedBy: ref) {
            guard !opened.isDerived else { throw Self.notAFile(opened) }
            return opened.path
        }
        let resolved: String
        do {
            resolved = try buffers.resolveApprovedPath(ref)
        } catch {
            throw addingOpenedFilesHint(to: error, reference: ref)
        }
        if mustExist && !FileManager.default.fileExists(atPath: resolved) {
            throw addingOpenedFilesHint(to: LamHostError.notFound("No file at '\(resolved)'"), reference: ref)
        }
        return resolved
    }

    /// Appends the opened-file list to "outside approved roots" and "not found" errors. Other errors pass through.
    func addingOpenedFilesHint(to error: Error, reference ref: String) -> Error {
        guard let hostError = error as? LamHostError else { return error }
        let hint = openedFilesHint(for: ref)
        switch hostError {
        case .unauthorized(let message): return LamHostError.unauthorized(message + ". " + hint)
        case .notFound(let message): return LamHostError.notFound(message + ". " + hint)
        default: return error
        }
    }

    /// What the agent should do next when a path did not resolve: use an opened file, or ask the user to open one.
    func openedFilesHint(for ref: String, limit: Int = 12) -> String {
        let opened = listOpenedFiles()
        let askUser = "ask the user to open it in the Stage Hub (⌘O or drag-and-drop) or to add its folder, rather than searching the filesystem."
        guard !opened.isEmpty else {
            return "No files are open in the Stage Hub. If the user mentioned this file, \(askUser)"
        }

        var parts: [String] = []
        let wantedName = URL(fileURLWithPath: ref).lastPathComponent.lowercased()
        var sameName = opened.filter { $0.name.lowercased() == wantedName }
        if sameName.isEmpty {
            // `/wrong/dir/mini_hull` still points at an opened `mini_hull.json`
            sameName = opened.filter { $0.name.lowercased().hasPrefix(wantedName + ".") }
        }
        if sameName.count == 1, let match = sameName.first {
            parts.append("Did you mean the opened file `\(match.name)` (id \(match.id)) at `\(match.path)`?")
        }
        let shown = opened.prefix(limit).map { Self.describeOpenedFile($0) }.joined(separator: "; ")
        let more = opened.count > limit ? "; and \(opened.count - limit) more (see `stage_info`)" : ""
        parts.append("Files opened in the Stage Hub: \(shown)\(more).")
        parts.append("Pass one of these by name, id or path. If the file is not listed, \(askUser)")
        return parts.joined(separator: " ")
    }

    static func describeOpenedFile(_ file: StageOpenedFile) -> String {
        let memory = file.isDerived ? "in memory, " : ""
        return "`\(file.name)` (id \(file.id), \(memory)\(file.kind): \(file.summary))"
    }

    /// The error for a tool that reads a file when it is given an artifact row, which exists only as GPU buffers.
    static func notAFile(_ row: StageOpenedFile) -> LamHostError {
        let source = row.derivation.map { " made from `\($0.sourceName)` by \($0.bundle)" } ?? ""
        return .invalidRequest(
            "`\(row.name)` (id \(row.id)) is an artifact held in memory\(source), not a file. "
                + "Use its buffers \(row.bufferIDs) directly, or pass its id to `provide_from_file` to make something from it."
        )
    }
}
