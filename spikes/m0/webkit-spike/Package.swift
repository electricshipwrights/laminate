// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "M0WebKitSpike",
    platforms: [.macOS(.v15)],
    targets: [
        .executableTarget(
            name: "M0WebKitSpike",
            linkerSettings: [
                .linkedFramework("AppKit"),
                .linkedFramework("WebKit"),
                .linkedFramework("Metal"),
                .linkedFramework("QuartzCore"),
            ]
        ),
    ]
)
