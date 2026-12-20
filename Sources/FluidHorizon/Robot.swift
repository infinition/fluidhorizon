import SceneKit
import SwiftUI

extension NSColor {
  convenience init(hex: Int) {
    self.init(
      srgbRed: CGFloat((hex >> 16) & 255) / 255, green: CGFloat((hex >> 8) & 255) / 255,
      blue: CGFloat(hex & 255) / 255, alpha: 1)
  }
}
func vector(_ v: [Float]) -> SCNVector3 { SCNVector3(v[0], v[1], v[2]) }
func robotMatrix(_ t: [Float]) -> simd_float4x4 {
  .init(
    columns: (
      .init(t[3], t[6], t[9], 0), .init(t[4], t[7], t[10], 0), .init(t[5], t[8], t[11], 0),
      .init(t[0], t[1], t[2], 1)
    ))
}
final class Stage: SCNView {
  let arena = SCNNode(), cam = SCNNode()
  var robot: [SCNNode] = [], lines: [[SCNNode]] = []
  let object = SCNNode(), aim = SCNNode(), wall = SCNNode(), spot = SCNNode()
  var angle = -1
  static weak var current: Stage?
  func paint(_ shape: SCNGeometry, _ hex: Int, _ lit: Bool = true) -> SCNGeometry {
    let mat = SCNMaterial()
    mat.diffuse.contents = NSColor(hex: hex)
    mat.lightingModel = lit ? .blinn : .constant
    mat.isDoubleSided = true
    if lit {
      mat.specular.contents = NSColor(white: 0.16, alpha: 1)
      mat.shininess = 0.32
    }
    shape.materials = [mat]
    return shape
  }
  func box(_ w: CGFloat, _ h: CGFloat, _ d: CGFloat, _ r: CGFloat = 0) -> SCNBox {
    SCNBox(width: w, height: h, length: d, chamferRadius: r)
  }
  func build(_ meshes: [Mesh], _ ids: [Int]) {
    Stage.current = self
    scene = SCNScene()
    let root = scene!.rootNode
    backgroundColor = NSColor(hex: 0x151f2c)
    antialiasingMode = .multisampling4X
    preferredFramesPerSecond = 30
    arena.eulerAngles.x = -.pi / 2
    root.addChildNode(arena)
    let camera = SCNCamera()
    camera.zNear = 0.01
    camera.zFar = 8
    camera.fieldOfView = 31
    cam.camera = camera
    root.addChildNode(cam)
    allowsCameraControl = true
    defaultCameraController.interactionMode = .orbitTurntable
    defaultCameraController.inertiaEnabled = false
    defaultCameraController.worldUp = SCNVector3(0, 1, 0)
    reset()
    for (i, p) in [SCNVector3(0, 1, 0), SCNVector3(0.35, 1, 0.5), SCNVector3(-0.2, 0.45, -0.6)]
      .enumerated()
    {
      let node = SCNNode()
      let illumination = SCNLight()
      illumination.type = i == 0 ? .ambient : .directional
      illumination.intensity = [480, 790, 480][i]
      illumination.color = NSColor(hex: i == 1 ? 0xfff5e1 : 0xe0f3ff)
      node.light = illumination
      node.position = p
      node.look(at: SCNVector3(0.12, 0, 0))
      root.addChildNode(node)
      if i == 1 {
        illumination.castsShadow = true
        illumination.shadowColor = NSColor.black.withAlphaComponent(0.48)
        illumination.shadowRadius = 5
        illumination.shadowSampleCount = 8
        illumination.shadowMapSize = CGSize(width: 1024, height: 1024)
        illumination.orthographicScale = 0.55
        illumination.zNear = 0.05
        illumination.zFar = 2.5
      }
    }
    let base = SCNNode(geometry: paint(box(3, 3, 0.006), 0x1b2837))
    base.position.z = -0.0033
    arena.addChildNode(base)
    let grid = SCNNode()
    for i in -28...28 {
      for j in 0...1 {
        let bar = SCNNode(
          geometry: paint(
            box(2.8, i % 5 == 0 ? 0.0007 : 0.00038, 0.0001), i % 5 == 0 ? 0x384c60 : 0x293b4e, false
          ))
        if j == 0 {
          bar.position.y = CGFloat(i) * 0.05
        } else {
          bar.eulerAngles.z = .pi / 2
          bar.position.x = CGFloat(i) * 0.05
        }
        grid.addChildNode(bar)
      }
    }
    arena.addChildNode(grid.flattenedClone())
    let bodies: [SCNGeometry] = meshes.map { mesh in
      func source(_ b: Data, _ key: SCNGeometrySource.Semantic) -> SCNGeometrySource {
        SCNGeometrySource(
          data: b, semantic: key, vectorCount: b.count / 12, usesFloatComponents: true,
          componentsPerVector: 3, bytesPerComponent: 4, dataOffset: 0, dataStride: 12)
      }
      let geo = SCNGeometry(
        sources: [source(mesh.v, .vertex), source(mesh.n, .normal)],
        elements: [
          SCNGeometryElement(
            data: mesh.f, primitiveType: .triangles, primitiveCount: mesh.f.count / 12,
            bytesPerIndex: 4)
        ])
      return paint(geo, mesh.motor ? 0x354151 : 0xffb637)
    }
    for id in ids where bodies.indices.contains(id) {
      let node = SCNNode(geometry: bodies[id])
      arena.addChildNode(node)
      robot.append(node)
    }
    object.geometry = paint(box(0.032, 0.032, 0.032, 0.0014), 0xff385e)
    aim.geometry = paint(SCNTorus(ringRadius: 0.0407, pipeRadius: 0.0014), 0x4effc8, false)
    aim.eulerAngles.x = .pi / 2
    let disc = SCNNode(geometry: paint(SCNCylinder(radius: 0.041, height: 0.0004), 0x21c694, false))
    disc.opacity = 0.24
    aim.addChildNode(disc)
    spot.geometry = paint(box(0.036, 0.036, 0.036, 0.002), 0xfc4366)
    wall.geometry = paint(box(0.23, 0.024, 0.162, 0.001), 0x3886ad)
    wall.position = SCNVector3(0.28, 0, 0.081)
    for node in [object, aim, spot, wall] { arena.addChildNode(node) }
    for (i, color) in [0x47f5cc, 0xc0a1ff, 0xff7992].enumerated() {
      let shape = paint(SCNSphere(radius: i == 1 ? 0.0034 : 0.0022), color, false)
      shape.firstMaterial?.readsFromDepthBuffer = false
      lines.append(
        (0..<(i == 1 ? 10 : 80)).map { _ in
          let node = SCNNode(geometry: shape)
          node.renderingOrder = 100 + i
          node.castsShadow = false
          arena.addChildNode(node)
          return node
        })
    }
  }
  func reset() {
    let center = SCNVector3(0.137, 0.133, 0)
    cam.position = SCNVector3(0.62, 0.43, 0.735)
    cam.look(at: center)
    cam.camera?.fieldOfView = 31
    pointOfView = cam
    defaultCameraController.pointOfView = cam
    defaultCameraController.target = center
  }
  func display(_ lab: Lab) {
    guard let r = lab.replay, let f = lab.current else { return }
    if angle != lab.camera {
      angle = lab.camera
      reset()
    }
    for (node, t) in zip(robot, f.parts) { node.simdTransform = robotMatrix(t) }
    object.isHidden = f.cube == nil
    aim.isHidden = object.isHidden
    spot.isHidden = !object.isHidden
    if let c = f.cube { object.simdTransform = robotMatrix(c) }
    aim.position = vector(f.goal)
    spot.position = aim.position
    wall.isHidden = r.task != "detour"
    let t = lab.frame
    let paths = [
      r.frames[max(0, t - 79)...t].map(\.tip), lab.showFuture ? f.future ?? [] : [],
      lab.showOther ? Array((lab.other?.frames ?? []).prefix(t + 1).suffix(80)).map(\.tip) : [],
    ]
    for (nodes, path) in zip(lines, paths) {
      for (i, n) in nodes.enumerated() {
        n.isHidden = i >= path.count
        if !n.isHidden { n.position = vector(path[i]) }
      }
    }
    setNeedsDisplay(bounds)
  }
}
struct RobotView: NSViewRepresentable {
  @ObservedObject var lab: Lab
  func makeNSView(context: Context) -> Stage {
    let view = Stage(frame: .zero)
    view.build(lab.meshes, lab.replay?.ids ?? [])
    return view
  }
  func updateNSView(_ v: Stage, context: Context) { v.display(lab) }
}
