import SwiftUI

struct Comparisons: View {
  @ObservedObject var lab: Lab
  @State var suite = "decoy"
  @State var source = "blur"
  var body: some View {
    VStack(alignment: .leading, spacing: 15) {
      picker(
        "testName",
        [
          "decoy", "delay", "test", "control.confirm", "change.change", "reflex.test",
          "reflex.shift",
        ], $suite)
      if !suite.contains(".") {
        picker("input", ["blur", "fluid", "rgb", "red", "stem", "random", "residual"], $source)
      }
      note("why." + suite)
      Divider()
      let rows = lab.scores.filter { $0.suite == suite && ($0.view == "all" || $0.view == source) }
      ForEach(rows, id: \.method) { r in
        VStack(spacing: 6) {
          HStack {
            Text(l("method." + r.method)).fontWeight(.medium)
            Spacer()
            if suite.hasPrefix("reflex") {
              Text(l("refusals") + num(r.error)).foregroundStyle(muted)
            }
            Text("\(r.wins) / \(r.total)").monospacedDigit().frame(width: 90, alignment: .trailing)
            Text(percent(Double(r.wins) / Double(r.total))).monospacedDigit().foregroundStyle(mint)
              .frame(width: 88, alignment: .trailing)
          }
          ProgressView(value: Double(r.wins), total: Double(r.total)).tint(mint)
        }
      }
      note("whyCounts")
      if suite == "decoy" {
        Button(l("watch")) {
          lab.load("decoy")
          lab.toggle()
        }
      }
    }.card()
  }
}
struct Measures: View {
  @ObservedObject var lab: Lab
  var body: some View {
    VStack(alignment: .leading, spacing: 18) {
      title("question")
      note("pairedTest")
      Grid(alignment: .leading, horizontalSpacing: 22, verticalSpacing: 18) {
        GridRow {
          Text(l("metric"))
          Text(l("motion"))
          Text(l("anchor"))
        }.foregroundStyle(mint)
        row("side", \.accuracy, 0)
        row("target", \.target, 1)
        row("tip", \.tip, 1)
        row("actions", \.paired, 0)
        row("rank", \.rank, 2)
        row("sensitivity", \.ratio, 0)
      }.monospacedDigit()
      Divider()
      title("lesson")
      note("takeaway")
      note("explained")
    }.card()
  }
  func row(_ k: String, _ path: KeyPath<Measure, Double>, _ format: Int) -> some View {
    GridRow {
      Text(l(k))
      ForEach(["motion", "anchor"], id: \.self) { group in
        let a = lab.measures.filter { $0.group == group }
        let value = a.map { $0[keyPath: path] }.reduce(0, +) / Double(max(1, a.count))
        Text(
          a.isEmpty
            ? l("na") : (format == 1 ? mm(value) : format == 0 ? percent(value) : num(value, 1)))
      }
    }
  }
}
struct Jobs: View {
  @ObservedObject var lab: Lab
  var body: some View {
    VStack(alignment: .leading, spacing: 16) {
      if lab.page == "lab" {
        if !lab.available { note("missing").card() }
        VStack(alignment: .leading, spacing: 12) {
          title("try")
          if lab.models.isEmpty {
            note("noModels")
          } else {
            picker("checkpoint", lab.models, $lab.model)
          }
          picker("task", ["reach", "place", "push", "relay", "detour"], $lab.task)
          picker("mode", ["short", "adaptive", "fixed", "split", "randomsplit", "flat"], $lab.mode)
          picker("noiseType", ["clean", "noise", "black", "occlusion"], $lab.noise)
          Stepper(l("seed") + String(lab.seed), value: $lab.seed, in: 1...999999)
          Button(l("run")) { lab.start(train: false) }.disabled(lab.models.isEmpty)
          note("simulateHelp")
        }.card().disabled(lab.busy || !lab.available)
        VStack(alignment: .leading, spacing: 12) {
          title("train")
          picker("arch", ["pde", "nodiff", "vit", "full", "v1"], $lab.architecture)
          picker("objective", ["base", "motion", "anchor"], $lab.objective)
          Stepper(l("steps") + String(lab.steps), value: $lab.steps, in: 10...5000, step: 10)
          Button(l("startTrain")) { lab.start(train: true) }
          note("trainingHelp")
        }.card().disabled(lab.busy || !lab.available)
      } else {
        HStack {
          title("files")
          Spacer()
          Button(l("refresh")) { lab.refresh() }
        }
        ForEach(lab.runs) { run in
          HStack {
            Image(systemName: run.isReplay ? "play.rectangle" : "shippingbox").foregroundStyle(mint)
            Text(run.id).textSelection(.enabled)
            Spacer()
            Text(run.date.formatted(.dateTime.locale(locale).day().month().hour().minute()))
              .foregroundStyle(muted)
            Button(l(run.isReplay ? "review" : "use")) {
              if run.isReplay {
                lab.load(run.id)
              } else {
                lab.model = run.id
                lab.page = "lab"
              }
            }.disabled(lab.busy)
          }.card()
        }
      }
    }
  }
}
struct Status: View {
  @ObservedObject var lab: Lab
  var body: some View {
    VStack(alignment: .leading, spacing: 10) {
      HStack {
        if lab.busy { ProgressView().controlSize(.small) }
        title(lab.status)
        Spacer()
        if let path = lab.log {
          Button(l("log")) { NSWorkspace.shared.activateFileViewerSelecting([path]) }
        }
        if lab.busy { Button(l("stop")) { lab.stop() } }
      }
      if !lab.message.isEmpty { Text(lab.message) }
      if let value = lab.loss.last {
        Text(l("steps") + String(lab.iteration) + l("loss") + num(value, 4))
        graph(lab.loss, lab.loss.count - 1)
      }
    }.card()
  }
}
