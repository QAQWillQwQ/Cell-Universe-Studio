// From the Studio root: clang -fobjc-arc -Wno-deprecated-declarations -framework
// Cocoa -framework WebKit scripts/prepare_floating_glows.m -o /tmp/bake-glows
// Run the binary with the startup_floating resource directory as its argument.
// The in-process WebKit view renders the same SVG strokes and filters as the app.
#import <Cocoa/Cocoa.h>
#import <WebKit/WebKit.h>

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 2) return 2;
        [NSApplication sharedApplication];
        NSURL *resources = [NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]] isDirectory:YES];
        NSURL *scriptDir = [[NSURL fileURLWithPath:@(__FILE__)] URLByDeletingLastPathComponent];
        NSError *error = nil;
        NSString *scene = [NSString stringWithContentsOfURL:[resources URLByAppendingPathComponent:@"index.html"] encoding:NSUTF8StringEncoding error:&error];
        NSString *bake = [NSString stringWithContentsOfURL:[scriptDir URLByAppendingPathComponent:@"prepare_floating_glows.js"] encoding:NSUTF8StringEncoding error:&error];
        if (!scene || !bake) { NSLog(@"%@", error); return 1; }
        WebView *view = [[WebView alloc] initWithFrame:NSMakeRect(0, 0, 1024, 700) frameName:nil groupName:nil];
        view.drawsBackground = NO;
        view.mainFrame.frameView.allowsScrolling = NO;
        [view.mainFrame loadHTMLString:scene baseURL:resources];
        NSDate *deadline = [NSDate dateWithTimeIntervalSinceNow:10];
        while (![[view stringByEvaluatingJavaScriptFromString:@"document.querySelectorAll('.letter').length === 18"] boolValue]) {
            if (deadline.timeIntervalSinceNow <= 0) return 1;
            [[NSRunLoop currentRunLoop] runUntilDate:[NSDate dateWithTimeIntervalSinceNow:.01]];
        }
        NSString *result = [view stringByEvaluatingJavaScriptFromString:bake];
        NSDictionary *atlas = [NSJSONSerialization JSONObjectWithData:[result dataUsingEncoding:NSUTF8StringEncoding] options:0 error:&error];
        if (!atlas[@"height"] || !atlas[@"css"]) { NSLog(@"Invalid atlas layout: %@", result); return 1; }
        NSSize size = NSMakeSize(view.bounds.size.width, [atlas[@"height"] integerValue]);
        view.frame = (NSRect){NSZeroPoint, size};
        for (int scale = 1; scale <= 2; scale++) {
            NSBitmapImageRep *pixels = [[NSBitmapImageRep alloc] initWithBitmapDataPlanes:nil pixelsWide:size.width * scale pixelsHigh:size.height * scale bitsPerSample:8 samplesPerPixel:4 hasAlpha:YES isPlanar:NO colorSpaceName:NSDeviceRGBColorSpace bytesPerRow:0 bitsPerPixel:0];
            pixels.size = size;
            memset(pixels.bitmapData, 0, pixels.bytesPerRow * pixels.pixelsHigh);
            [view cacheDisplayInRect:view.bounds toBitmapImageRep:pixels];
            NSString *filename = [NSString stringWithFormat:@"glows%dx.png", scale];
            if (![[pixels representationUsingType:NSBitmapImageFileTypePNG properties:@{}] writeToURL:[resources URLByAppendingPathComponent:filename] options:NSDataWritingAtomic error:&error]) { NSLog(@"%@", error); return 1; }
        }
        if (![atlas[@"css"] writeToURL:[resources URLByAppendingPathComponent:@"glows.css"] atomically:YES encoding:NSUTF8StringEncoding error:&error]) { NSLog(@"%@", error); return 1; }
    }
    return 0;
}
