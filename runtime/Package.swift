// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "LaminateRuntime",
    platforms: [.macOS(.v15)],
    products: [
        .library(name: "CLamABI", targets: ["CLamABI"]),
        .library(name: "LamHostKit", targets: ["LamHostKit"]),
        .library(name: "LamStageKit", targets: ["LamStageKit"]),
        .executable(name: "lam-app", targets: ["LamAppCLI"]),
        .executable(name: "lam-stage", targets: ["LamStageCLI"]),
    ],
    dependencies: [
        .package(url: "https://github.com/migueldeicaza/SwiftTerm.git", "1.21.0"..<"1.99.0"),
    ],
    targets: [
        .target(
            name: "CLamABI",
            path: "Sources/CLamABI",
            publicHeadersPath: "include"
        ),
        .target(
            name: "LamHostKit",
            dependencies: ["CLamABI"],
            path: "Sources/LamHostKit",
            linkerSettings: [
                .linkedFramework("AppKit"),
                .linkedFramework("WebKit"),
                .linkedFramework("Metal"),
                .linkedFramework("QuartzCore"),
            ]
        ),
        .target(
            name: "LamStageKit",
            dependencies: [
                "LamHostKit",
                "CLamABI",
                .product(name: "SwiftTerm", package: "SwiftTerm"),
            ],
            path: "Sources/LamStageKit",
            linkerSettings: [
                .linkedFramework("AppKit"),
                .linkedFramework("Metal"),
                .linkedFramework("QuartzCore"),
                .linkedFramework("CoreGraphics"),
                .linkedFramework("CoreText"),
            ]
        ),
        .executableTarget(
            name: "LamAppCLI",
            dependencies: ["LamHostKit"],
            path: "Sources/LamAppCLI"
        ),
        .executableTarget(
            name: "LamStageCLI",
            dependencies: ["LamStageKit", "LamHostKit"],
            path: "Sources/LamStageCLI"
        ),
        .testTarget(
            name: "LamHostKitTests",
            dependencies: ["LamHostKit", "CLamABI"],
            path: "Tests/LamHostKitTests"
        ),
        .testTarget(
            name: "LamStageKitTests",
            dependencies: ["LamStageKit", "LamHostKit", "CLamABI"],
            path: "Tests/LamStageKitTests"
        ),
    ]
)
