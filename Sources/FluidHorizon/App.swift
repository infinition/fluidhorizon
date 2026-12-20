import SwiftUI

let mint = Color(nsColor: .init(hex: 0x50e4bf))
let violet = Color(nsColor: .init(hex: 0xc0a1ff))
let muted = Color(nsColor: .init(hex: 0xa7b7cc))
let panel = Color(nsColor: .init(hex: 0x18202d))
let canvas = Color(nsColor: .init(hex: 0x0d131e))
extension View {
  func card() -> some View {
    self.padding(18).frame(maxWidth: .infinity, alignment: .leading).background(
      panel, in: RoundedRectangle(cornerRadius: 16)
    ).overlay(RoundedRectangle(cornerRadius: 16).stroke(.white.opacity(0.08)))
  }
}
func note(_ k: String) -> some View {
  Text(l(k)).foregroundStyle(muted).lineSpacing(3).fixedSize(horizontal: false, vertical: true)
}
func title(_ k: String) -> some View { Text(l(k)).font(.system(size: 16, weight: .semibold)) }
func picker(_ key: String, _ values: [String], _ binding: Binding<String>) -> some View {
  Picker(l(key), selection: binding) { ForEach(values, id: \.self) { Text(l($0)).tag($0) } }
}
func legendMark(_ k: String, _ tint: Color) -> some View {
  HStack(spacing: 6) {
    Circle().fill(tint).frame(width: 7, height: 7)
    Text(l(k)).font(.callout)
  }
}
func graph(_ values: [Double], _ index: Int) -> some View {
  Canvas { context, size in
    let minY = values.min() ?? 0
    let span = max(0.001, (values.max() ?? 1) - minY)
    func point(_ i: Int) -> CGPoint {
      .init(
        x: size.width * Double(i) / Double(max(1, values.count - 1)),
        y: 5 + (size.height - 10) * (1 - (values[i] - minY) / span))
    }
    guard values.indices.contains(index) else { return }
    var line = Path()
    line.addLines(values.indices.map(point))
    context.stroke(line, with: .color(mint), lineWidth: 2)
    line.addLine(to: .init(x: size.width, y: size.height))
    line.addLine(to: .init(x: 0, y: size.height))
    context.fill(
      line,
      with: .linearGradient(
        .init(colors: [mint.opacity(0.23), mint.opacity(0.01)]), startPoint: .zero,
        endPoint: .init(x: 0, y: size.height)))
    let p = point(index)
    context.fill(
      Path(ellipseIn: CGRect(x: p.x - 4, y: p.y - 4, width: 8, height: 8)), with: .color(.white))
  }.frame(height: 50)
}
struct Home: View {
  @ObservedObject var lab: Lab
  var body: some View {
    GeometryReader { g in
      let wide = g.size.width >= 1060
      let compact = g.size.width < 950
      HStack(spacing: 0) {
        VStack(alignment: .leading, spacing: 9) {
          HStack {
            Image(systemName: "water.waves").font(.title).foregroundStyle(mint).frame(width: 28)
            if !compact { Text(l("app")).font(.system(size: 18, weight: .bold)) }
          }.padding(.horizontal, 10).padding(.bottom, 26)
          ForEach(tabs.indices, id: \.self) { i in
            let selected = lab.page == tabs[i]
            Button {
              lab.page = tabs[i]
            } label: {
              HStack(spacing: 12) {
                Image(systemName: icons[i]).frame(width: 24).font(.system(size: 16))
                if !compact {
                  Text(l(tabs[i])).fontWeight(.medium)
                  Spacer()
                }
              }.foregroundStyle(selected ? mint : muted).padding(12)
                .background(
                  selected ? mint.opacity(0.11) : Color.clear,
                  in: RoundedRectangle(cornerRadius: 10))
            }.buttonStyle(.plain).help(l(tabs[i]))
          }
          Spacer()
          if lab.busy { ProgressView().controlSize(.small).padding() }
          if !compact {
            legendMark("local", mint).padding(10)
            note("hardware").font(.caption).padding(.horizontal, 10)
          }
        }.padding(.horizontal, 12).padding(.vertical, 24).frame(width: compact ? 72 : 207)
          .background(panel.opacity(0.60))
        ScrollView {
          VStack(alignment: .leading, spacing: 16) {
            HStack {
              VStack(alignment: .leading, spacing: 6) {
                Text(l(lab.page + ".title")).font(.system(size: 26, weight: .bold))
                note(
                  lab.page == "simulation" && lab.current?.cube == nil
                    ? "pointing" : lab.page + ".note")
              }
              Spacer()
              if lab.page == "simulation" {
                Button {
                  lab.page = "lab"
                } label: {
                  Label(l("new"), systemImage: "plus").padding(5)
                }.buttonStyle(.borderedProminent).tint(mint).foregroundStyle(canvas)
              }
            }.padding(.bottom, 4)
            if lab.busy || (lab.status != "ready" && lab.page == "lab") { Status(lab: lab) }
            switch lab.page {
            case "simulation":
              if let r = lab.replay, let f = lab.current {
                let layout =
                  wide
                  ? AnyLayout(HStackLayout(alignment: .top, spacing: 16))
                  : AnyLayout(VStackLayout(spacing: 16))
                layout {
                  player(r, f, height: max(330, min(620, g.size.height - 353)))
                  details(r, f).frame(width: wide ? 265 : nil)
                }
                fields(f)
              } else {
                note("missing").card()
              }
            case "planning": Comparisons(lab: lab)
            case "vision": Measures(lab: lab)
            default: Jobs(lab: lab)
            }
          }.padding(24).frame(maxWidth: 1450)
        }
      }.background(canvas)
    }.foregroundStyle(.white).tint(mint).preferredColorScheme(.dark)
  }
  func player(_ r: Replay, _ f: Frame, height: CGFloat) -> some View {
    VStack(spacing: 14) {
      HStack {
        Menu {
          ForEach(lab.samples + lab.runs.filter(\.isReplay).map(\.id), id: \.self) { key in
            Button(l("demo." + key) == "demo." + key ? key : l("demo." + key)) { lab.load(key) }
          }
        } label: {
          title(demos.contains(lab.name) ? "demo." + lab.name : lab.name)
        }.menuStyle(.borderlessButton).fixedSize()
        Spacer()
        Button {
          lab.camera += 1
        } label: {
          Image(systemName: "viewfinder")
        }.help(l("camera"))
      }
      RobotView(lab: lab).frame(maxWidth: .infinity).frame(height: height).clipShape(
        RoundedRectangle(cornerRadius: 12)
      )
      .overlay(alignment: .topLeading) {
        legendMark("replay", mint).padding(10).background(canvas.opacity(0.8), in: Capsule())
          .padding(12).allowsHitTesting(false)
      }
      .overlay(alignment: .bottomTrailing) {
        Text(l("orbit")).font(.caption).foregroundStyle(muted).padding(12).allowsHitTesting(false)
      }
      HStack(spacing: 12) {
        Button {
          lab.pause()
          lab.frame = 0
        } label: {
          Image(systemName: "backward.end.fill")
        }.help(l("restart"))
        Button {
          lab.toggle()
        } label: {
          Image(systemName: lab.playing ? "pause.fill" : "play.fill").foregroundStyle(canvas).frame(
            width: 34, height: 34
          ).background(mint, in: Circle())
        }.keyboardShortcut(.space, modifiers: []).help(l("play"))
        Button {
          lab.pause()
          lab.frame = min(lab.end, lab.frame + 1)
        } label: {
          Image(systemName: "forward.frame.fill")
        }.help(l("next"))
        Slider(
          value: Binding(
            get: { Double(lab.frame) },
            set: {
              lab.pause()
              lab.frame = Int($0)
            }), in: 0...Double(max(1, lab.end))
        ).accessibilityLabel(l("time"))
        Text(num(Double(lab.frame) * 0.04, 2) + l("seconds")).monospacedDigit()
        Picker(l("speed"), selection: $lab.speed) {
          ForEach([0.25, 0.5, 1.0, 2.0], id: \.self) {
            Text($0.formatted(.number.locale(locale)) + l("times"))
          }
        }.labelsHidden().frame(width: 70).onChange(of: lab.speed) {
          if lab.playing {
            lab.pause()
            lab.toggle()
          }
        }
      }.buttonStyle(.plain)
      Divider()
      HStack {
        legendMark("actual", mint)
        Spacer()
        if r.frames.first?.future != nil {
          Toggle(isOn: $lab.showFuture) { legendMark("forecast", violet) }
        }
        if lab.other != nil { Toggle(isOn: $lab.showOther) { legendMark("other", .pink) } }
      }
    }.card()
  }
  func details(_ r: Replay, _ f: Frame) -> some View {
    VStack(alignment: .leading, spacing: 15) {
      title("goal." + r.task)
      note(demos.contains(lab.name) ? "about." + lab.name : "about.run")
      Divider()
      note(f.cube == nil ? "tipgap" : "gap")
      Text(mm(f.distance)).font(.system(size: 31, weight: .semibold, design: .rounded))
        .foregroundStyle(mint).monospacedDigit()
      graph(r.frames.map(\.distance), lab.frame)
      HStack {
        note("start")
        Spacer()
        note("end")
      }.font(.caption)
      if let cube = f.cube {
        HStack {
          note("height")
          Spacer()
          Text(mm(Double(cube[2]) * 1000))
        }
        HStack {
          note("touch")
          Spacer()
          legendMark(f.contact ? "yes" : "no", f.contact ? mint : muted)
        }
      }
      Divider()
      legendMark(r.success ? "won" : "lost", r.success ? mint : .orange).fontWeight(.bold)
      Text(l("finish") + mm(r.frames.last!.distance)).monospacedDigit()
      note("rule." + r.task).font(.callout)
      if let other = lab.other, lab.showOther {
        Text(l("compare") + mm(other.frames[lab.frame].distance)).foregroundStyle(.pink)
      }
      if let s = f.splits {
        note("splitHelp")
        Text(s.map { percent($0) }.joined(separator: "   ")).foregroundStyle(mint)
      }
    }.card()
  }
  @ViewBuilder func fields(_ f: Frame) -> some View {
    if let a = f.reaction, let b = f.diffusion {
      DisclosureGroup(l("inside")) {
        HStack(spacing: 18) {
          ForEach([a, b].indices, id: \.self) { i in
            let v = [a, b][i]
            VStack {
              Text(l(i == 0 ? "localField" : "flow"))
              LazyVGrid(
                columns: Array(repeating: GridItem(.fixed(20), spacing: 3), count: 4), spacing: 3
              ) {
                ForEach(v.indices, id: \.self) { j in
                  RoundedRectangle(cornerRadius: 3).fill(
                    (i == 0 ? mint : violet).opacity(0.1 + 0.9 * v[j] / max(0.00001, v.max() ?? 1))
                  ).frame(height: 20)
                }
              }.frame(width: 96)
            }
          }
          VStack(alignment: .leading, spacing: 7) {
            Text(lab.replay?.model ?? "")
            note("fieldHelp")
            note("forecastHelp")
          }
        }.padding(.top, 10)
      }.card()
    }
  }
}

final class Delegate: NSObject, NSApplicationDelegate {
  var window: NSWindow!
  let lab = Lab()
  func applicationDidFinishLaunching(_ notification: Notification) {
    NSApp.setActivationPolicy(.regular)
    let w = NSWindow(
      contentRect: NSRect(x: 0, y: 0, width: 1250, height: 835),
      styleMask: [.titled, .resizable, .closable, .miniaturizable, .fullSizeContentView],
      backing: .buffered, defer: false)
    window = w
    w.title = l("app")
    w.titlebarAppearsTransparent = true
    w.titleVisibility = .hidden
    w.appearance = NSAppearance(named: .darkAqua)
    w.contentView = NSHostingView(
      rootView: Home(lab: lab).padding(.top, 25).background(canvas).ignoresSafeArea())
    w.minSize = NSSize(width: 730, height: 550)
    w.setContentSize(
      NSSize(
        width: min(1250, NSScreen.main!.visibleFrame.width - 30),
        height: min(835, NSScreen.main!.visibleFrame.height - 24)))
    if ProcessInfo.processInfo.environment["FH_SMALL"] != nil {
      w.setContentSize(NSSize(width: 754, height: 652))
    }
    w.center()
    w.makeKeyAndOrderFront(nil)
    NSApp.activate(ignoringOtherApps: true)
    if ProcessInfo.processInfo.environment["FH_SMOKE"] != nil {
      lab.page = "lab"
      lab.mode = "short"
      lab.start(train: false)
      func check() {
        if lab.busy {
          DispatchQueue.main.asyncAfter(deadline: .now() + 0.3) { check() }
          return
        }
        print(lab.status, lab.name, lab.end)
        NSApp.terminate(nil)
      }
      check()
    }
    if let path = ProcessInfo.processInfo.environment["FH_CAPTURE"] {
      lab.page = ProcessInfo.processInfo.environment["FH_PAGE"] ?? "simulation"
      lab.frame = min(77, lab.end)
      DispatchQueue.main.asyncAfter(deadline: .now() + 2) {
        guard let v = w.contentView, let bitmap = v.bitmapImageRepForCachingDisplay(in: v.bounds)
        else { return }
        v.cacheDisplay(in: v.bounds, to: bitmap)
        if let stage = Stage.current, let ctx = NSGraphicsContext(bitmapImageRep: bitmap) {
          NSGraphicsContext.saveGraphicsState()
          NSGraphicsContext.current = ctx
          var rect = stage.convert(stage.bounds, to: v)
          if v.isFlipped { rect.origin.y = v.bounds.height - rect.maxY }
          stage.snapshot().draw(in: rect)
          NSGraphicsContext.restoreGraphicsState()
        }
        try? bitmap.representation(using: .png, properties: [:])?.write(
          to: URL(fileURLWithPath: path))
        NSApp.terminate(nil)
      }
    }
  }
  func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
  func applicationWillTerminate(_ notification: Notification) {
    lab.pause()
    lab.stop()
  }
}
@main struct FluidHorizon: App {
  @NSApplicationDelegateAdaptor(Delegate.self) var delegate
  var body: some Scene { Settings { EmptyView() } }
}
