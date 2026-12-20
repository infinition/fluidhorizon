import Combine
import SwiftUI

let fm = FileManager.default
let repo = URL(
  fileURLWithPath: ProcessInfo.processInfo.environment["FH_ROOT"] ?? NSHomeDirectory()
    + "/Coding/FluidHorizon")
let work = repo.appendingPathComponent("work")
let dashboard = work.appendingPathComponent("dashboard")
let resources = Bundle.main.resourceURL ?? repo
func read<T: Decodable>(_ path: URL) -> T? {
  guard let data = try? Data(contentsOf: path) else { return nil }
  return try? JSONDecoder().decode(T.self, from: data)
}
func asset<T: Decodable>(_ key: String) -> T? {
  let path = "dashboard/\(key).json"
  return read(work.appendingPathComponent(path)) ?? read(resources.appendingPathComponent(path))
}
let language =
  UserDefaults.standard.string(forKey: "fhLanguage")
  ?? (Locale.preferredLanguages.first?.hasPrefix("fr") == true ? "fr" : "en")
let locale = Locale(identifier: language == "fr" ? "fr_FR" : "en_US")
let strings: [String: String] =
  read(resources.appendingPathComponent("locales/\(language).json")) ?? read(
    repo.appendingPathComponent("locales/\(language).json")) ?? [:]
func l(_ key: String) -> String { strings[key] ?? key }
func num(_ n: Double, _ digits: Int = 0) -> String {
  n.formatted(.number.locale(locale).precision(.fractionLength(digits)))
}
func mm(_ n: Double) -> String { num(n, 1) + l("mm") }
func percent(_ n: Double) -> String {
  n.formatted(.percent.locale(locale).precision(.fractionLength(1)))
}
struct Mesh: Decodable {
  let v, f, n: Data
  let motor: Bool
}
struct Frame: Decodable {
  let parts: [[Float]], tip, goal: [Float], cube: [Float]?
  let distance, jaw: Double, contact: Bool, stage: Int
  let reaction, diffusion, splits: [Double]?, future: [[Float]]?
}
struct Replay: Decodable {
  let frames: [Frame], ids: [Int], task: String, seed: Int, success: Bool, model: String?
}
struct Score: Decodable { let suite, view, method: String, wins, total: Int, error: Double }
struct Measure: Decodable {
  let group: String, seed: Int, rank, ratio, accuracy, paired, tip, target: Double
}
struct Run: Identifiable {
  let id: String, date: Date, isReplay: Bool
}
let demos = ["change", "latent", "decoy", "short", "adaptive", "teacher"]
let tabs = ["simulation", "planning", "vision", "lab", "history"]
let icons = [
  "move.3d", "point.3.connected.trianglepath.dotted", "eye", "slider.horizontal.3",
  "clock.arrow.circlepath",
]
final class Lab: ObservableObject {
  let scores: [Score] = asset("scores") ?? []
  let measures: [Measure] = asset("diagnostic") ?? []
  let meshes: [Mesh] = asset("meshes") ?? []
  @Published var page = "simulation" { didSet { if page != "simulation" { pause() } } }
  @Published var replay: Replay? = asset("change")
  @Published var name = "change"
  @Published var frame = 0
  @Published var speed = 1.0
  @Published var playing = false
  @Published var showFuture = true
  @Published var showOther = false
  @Published var camera = 0
  @Published var other: Replay? = asset("latent")
  @Published var runs: [Run] = []
  @Published var model = "motion-pde"
  @Published var task = "reach"
  @Published var mode = "adaptive"
  @Published var noise = "clean"
  @Published var architecture = "pde"
  @Published var objective = "motion"
  @Published var steps = 100
  @Published var seed = 21008
  @Published var busy = false
  @Published var status = "ready"
  @Published var loss: [Double] = []
  @Published var iteration = 0
  @Published var message = ""
  var available: Bool {
    fm.isExecutableFile(atPath: repo.appendingPathComponent(".venv/bin/python").path)
  }
  var log: URL?
  var job: Process?
  var cancelled = false
  private var clock: Timer?
  var end: Int { max(0, (replay?.frames.count ?? 1) - 1) }
  var current: Frame? { replay?.frames[frame] }
  var models: [String] { runs.filter { !$0.isReplay }.map(\.id) }
  var samples: [String] {
    demos.filter { key in
      [dashboard, resources.appendingPathComponent("dashboard")].contains {
        fm.fileExists(atPath: $0.appendingPathComponent(key + ".json").path)
      }
    }
  }
  init() {
    refresh()
    if replay == nil, let first = samples.first { load(first) }
    if !models.contains(model), let m = models.first { model = m }
  }
  func refresh() {
    runs = [work, dashboard].flatMap { folder -> [Run] in
      let files =
        (try? fm.contentsOfDirectory(
          at: folder, includingPropertiesForKeys: [.contentModificationDateKey])) ?? []
      return files.compactMap { url in
        let id = url.deletingPathExtension().lastPathComponent
        let replay = url.pathExtension == "json" && id.hasPrefix("run-")
        guard replay || url.pathExtension == "pt" else { return nil }
        return Run(
          id: id,
          date: (try? url.resourceValues(forKeys: [.contentModificationDateKey])
            .contentModificationDate) ?? .distantPast, isReplay: replay)
      }
    }.sorted { $0.date > $1.date }
  }
  func load(_ key: String) {
    guard let value: Replay = asset(key), !value.frames.isEmpty else {
      status = "error"
      return
    }
    pause()
    frame = 0
    name = key
    replay = value
    other = key == "change" ? asset("latent") : (key == "latent" ? asset("change") : nil)
    showOther = false
    page = "simulation"
  }
  func pause() {
    clock?.invalidate()
    clock = nil
    playing = false
  }
  func toggle() {
    if playing {
      pause()
      return
    }
    if frame == end { frame = 0 }
    playing = true
    clock = Timer.scheduledTimer(withTimeInterval: 0.04 / speed, repeats: true) { [weak self] _ in
      guard let self else { return }
      if self.frame < self.end { self.frame += 1 }
      if self.frame == self.end { self.pause() }
    }
  }
  func stop() {
    cancelled = true
    if job?.isRunning == true { job?.terminate() }
  }
  func start(train: Bool) {
    guard !busy else { return }
    let id = (train ? "lab-" : "run-") + UUID().uuidString.prefix(8).lowercased()
    let dir = "work/" + id
    let ckpt = "work/" + model + ".pt"
    let args = [
      "control", ckpt, "--tasks", task, "--modes", mode, "--noise", noise, "--seed", "\(seed)",
      "--episodes", "1", "--rounds", "2", "--limit",
      ["place", "push"].contains(task) ? "160" : "80", "--out", dir,
    ]
    let training = [
      "train", "--run", id, "--steps", "\(steps)", "--models", architecture, "--seed", "\(seed)",
      "--motion", objective == "base" ? "0" : "0.2", "--anchor",
      objective == "anchor" ? "0.15" : "0", "--batch", "16",
    ]
    let trace =
      dir + "/" + [model, mode, task, noise, String(seed)].joined(separator: "-") + ".npz"
    let tasks =
      train
      ? [training, ["probes", dir + "-" + architecture + ".pt"]]
      : [args, ["dashboard", "--trace", trace, "--model", ckpt, "--name", id]]
    let result = train ? id + "-" + architecture : id
    busy = true
    cancelled = false
    iteration = 0
    loss = []
    message = ""
    log = work.appendingPathComponent(id + ".log")
    execute(tasks, result: result, training: train)
  }
  func execute(_ tasks: [[String]], result: String, training: Bool) {
    guard let args = tasks.first else {
      refresh()
      busy = false
      status = "complete"
      if training { model = result } else { load(result) }
      return
    }
    status = "job." + args[0]
    let process = Process()
    let pipe = Pipe()
    job = process
    process.currentDirectoryURL = repo
    process.executableURL = repo.appendingPathComponent(".venv/bin/python")
    process.arguments = ["-u", "-m", "fluidhorizon." + args[0]] + args.dropFirst()
    process.environment = ProcessInfo.processInfo.environment.merging(["FH_LANG": "en"]) { _, b in b
    }
    process.standardOutput = pipe
    process.standardError = pipe
    guard let log else { return }
    do { try process.run() } catch {
      status = "error"
      message = error.localizedDescription
      busy = false
      job = nil
      return
    }
    DispatchQueue.global(qos: .userInitiated).async {
      if !fm.fileExists(atPath: log.path) { fm.createFile(atPath: log.path, contents: nil) }
      let file = try? FileHandle(forWritingTo: log)
      _ = try? file?.seekToEnd()
      var pending = ""
      while true {
        let chunk = pipe.fileHandleForReading.availableData
        if chunk.isEmpty { break }
        try? file?.write(contentsOf: chunk)
        pending += String(decoding: chunk, as: UTF8.self)
        while let i = pending.firstIndex(of: "\n") {
          let pieces = pending[..<i].split(separator: " ")
          pending.removeSubrange(...i)
          if pieces.count >= 4, pieces[0] == "Update",
            let step = Int(pieces[1].replacingOccurrences(of: ",", with: "")),
            let value = Double(pieces[3])
          {
            DispatchQueue.main.async {
              self.iteration = step
              self.loss.append(value)
            }
          }
        }
      }
      try? file?.close()
      process.waitUntilExit()
      DispatchQueue.main.async {
        self.job = nil
        if self.cancelled || process.terminationStatus != 0 {
          self.busy = false
          self.status = self.cancelled ? "stopped" : "error"
          self.refresh()
        } else {
          self.execute(Array(tasks.dropFirst()), result: result, training: training)
        }
      }
    }
  }
}
