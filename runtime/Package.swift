// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "LaminateRuntime",
    platforms: [.macOS(.v15)],
    products: [
        .library(name: "CLamABI", targets: ["CLamABI"]),
        .library(name: "LamCore", targets: ["LamCore"]),
        .library(name: "LamStageKit", targets: ["LamStageKit"]),
        .executable(name: "lam-stage", targets: ["LamStageCLI"]),
    ],
    targets: [
        .target(
            name: "CLamABI",
            path: "Sources/CLamABI",
            publicHeadersPath: "include"
        ),
        .target(
            name: "LamCore",
            dependencies: ["CLamABI"],
            path: "Sources/LamCore",
            linkerSettings: [
                .linkedFramework("Metal"),
                .linkedFramework("QuartzCore"),
            ]
        ),
        .target(
            name: "LamStageKit",
            dependencies: [
                "LamCore",
                "CLamABI",
            ],
            path: "Sources/LamStageKit",
            linkerSettings: [
                .linkedFramework("AppKit"),
                .linkedFramework("AVFoundation"),
                .linkedFramework("AVKit"),
                .linkedFramework("CoreGraphics"),
                .linkedFramework("CoreMedia"),
                .linkedFramework("CoreText"),
                .linkedFramework("CoreVideo"),
                .linkedFramework("Metal"),
                .linkedFramework("QuartzCore"),
            ]
        ),
        .executableTarget(
            name: "LamStageCLI",
            dependencies: ["LamStageKit", "LamCore"],
            path: "Sources/LamStageCLI"
        ),
        .testTarget(
            name: "LamCoreTests",
            dependencies: ["LamCore", "CLamABI"],
            path: "Tests/LamCoreTests"
        ),
        .testTarget(
            name: "LamStageKitTests",
            dependencies: ["LamStageKit", "LamCore", "CLamABI"],
            path: "Tests/LamStageKitTests"
        ),
    ]
)
