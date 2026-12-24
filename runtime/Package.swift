// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "LaminateRuntime",
    platforms: [.macOS(.v15)],
    products: [
        .library(name: "CLamABI", targets: ["CLamABI"]),
        .library(name: "LamHostKit", targets: ["LamHostKit"]),
        .executable(name: "lam-app", targets: ["LamAppCLI"]),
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
        .executableTarget(
            name: "LamAppCLI",
            dependencies: ["LamHostKit"],
            path: "Sources/LamAppCLI"
        ),
        .testTarget(
            name: "LamHostKitTests",
            dependencies: ["LamHostKit", "CLamABI"],
            path: "Tests/LamHostKitTests"
        ),
    ]
)
