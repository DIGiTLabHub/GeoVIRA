#import <Cocoa/Cocoa.h>
int main(int argc, char **argv) {
 @autoreleasepool {
  NSString *dir=[NSString stringWithUTF8String:argv[1]];
  for(int base=16;base<=512;base*=2) {
   if(base==64) continue;
   for(int scale=1;scale<=2;scale++) {
    int n=base*scale;
    NSBitmapImageRep *rep=[[NSBitmapImageRep alloc] initWithBitmapDataPlanes:NULL pixelsWide:n pixelsHigh:n bitsPerSample:8 samplesPerPixel:4 hasAlpha:YES isPlanar:NO colorSpaceName:NSDeviceRGBColorSpace bytesPerRow:0 bitsPerPixel:0];
    NSGraphicsContext.currentContext=[NSGraphicsContext graphicsContextWithBitmapImageRep:rep];
    CGContextRef c=NSGraphicsContext.currentContext.CGContext;
    CGContextScaleCTM(c,n/1024.,n/1024.);
    NSBezierPath *tile=[NSBezierPath bezierPathWithRoundedRect:NSMakeRect(68,68,888,888) xRadius:199 yRadius:199];
    NSGradient *gradient=[[NSGradient alloc] initWithStartingColor:[NSColor colorWithSRGBRed:0.04 green:0.15 blue:0.24 alpha:1] endingColor:[NSColor colorWithSRGBRed:0.04 green:0.48 blue:0.46 alpha:1]];
    [gradient drawInBezierPath:tile angle:60];
    CGContextSetLineCap(c,kCGLineCapRound);
    CGContextSetLineJoin(c,kCGLineJoinRound);
    CGContextSetLineWidth(c,36);
    CGContextSetRGBStrokeColor(c,0.88,1,0.97,1);
    for(int x=-1;x<=1;x+=2)for(int y=-1;y<=1;y+=2){
      CGContextMoveToPoint(c,512+x*145,512+y*294);
      CGContextAddLineToPoint(c,512+x*294,512+y*294);
      CGContextAddLineToPoint(c,512+x*294,512+y*145);
      CGContextStrokePath(c);
    }
    CGContextSetRGBStrokeColor(c,0.4,1,0.83,1);
    CGContextMoveToPoint(c,345,655);
    CGContextAddLineToPoint(c,510,346);
    CGContextAddLineToPoint(c,685,655);
    CGContextStrokePath(c);
    CGContextSetLineWidth(c,19);
    CGContextAddArc(c,510,346,167,1.06,2.06,0);
    CGContextStrokePath(c);
    CGContextSetRGBFillColor(c,1,1,1,1);
    for(NSValue *v in @[[NSValue valueWithPoint:NSMakePoint(345,655)],[NSValue valueWithPoint:NSMakePoint(510,346)],[NSValue valueWithPoint:NSMakePoint(685,655)]]){
      NSPoint p=v.pointValue;
      CGContextFillEllipseInRect(c,CGRectMake(p.x-42,p.y-42,84,84));
    }
    NSString *name=[NSString stringWithFormat:@"icon_%dx%d%@.png",base,base,scale==1?@"":@"@2x"];
    [[rep representationUsingType:NSBitmapImageFileTypePNG properties:@{}] writeToFile:[dir stringByAppendingPathComponent:name] atomically:YES];
   }
  }
 }
 return 0;
}
