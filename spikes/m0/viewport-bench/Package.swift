// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "M0ViewportBench",
    platforms: [.macOS(.v15)],
    targets: [
        .executableTarget(
            name: "M0ViewportBench",
            linkerSettings: [
                .linkedFramework("Metal"),
                .linkedFramework("QuartzCore"),
                .linkedFramework("AppKit"),
            ]
        ),
    ]
)
