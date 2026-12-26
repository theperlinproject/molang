#pragma once

namespace molang::gpu::detail_draw {
    // Both graphics languages accept this subset. The curve and mode are
    // compile-time literals at every call site, so unused arms can be removed.
    inline constexpr char easing[] = R"shader(
float molangBounce(float x) {
    if (x < 1.0/2.75) return 7.5625*x*x;
    if (x < 2.0/2.75) { x -= 1.5/2.75; return 7.5625*x*x+0.75; }
    if (x < 2.5/2.75) { x -= 2.25/2.75; return 7.5625*x*x+0.9375; }
    x -= 2.625/2.75;
    return 7.5625*x*x+0.984375;
}
float molangWave(float r, float offsetIndex) {
    precise float phase = r*10430.3779296875 + offsetIndex;
    int idx = abs(phase)<2147483648.0 ? int(phase) : 0;
    return sin(float(idx & 65535)*0.00009587379924);
}
float molangEase(int curve, int mode, float a, float b, float t) {
    precise float d = b-a;
    bool both = mode==2;
    precise float u = both ? t+t : t;
    bool risingOut = mode==1 || (both && u>=1.0);
    precise float k = both ? d*0.5 : d;
    float endVal = both ? 2.0 : 1.0;
    precise float x = risingOut ? u-endVal : u;
    if (curve==0) {
        if (!risingOut) return a+k*x*x;
        if (!both) return a-d*t*(t-2.0);
        return a-k*((u-1.0)*(u-3.0)-1.0);
    }
    if (curve==1) return risingOut ? a+k*(x*x*x+endVal) : a+k*x*x*x;
    if (curve==2) return risingOut ? a-k*(x*x*x*x-endVal) : a+k*x*x*x*x;
    if (curve==3) return risingOut ? a+k*(x*x*x*x*x+endVal) : a+k*x*x*x*x*x;
    if (curve==4) {
        if (both) return a-k*(molangWave(t*3.14159265,16384.0)-1.0);
        if (risingOut) return a+d*molangWave(t*1.57079633,0.0);
        return a+(d-d*molangWave(t*1.57079633,16384.0));
    }
    if (curve==5) return risingOut ? a+k*(endVal-exp2(-10.0*(both ? u-1.0 : t))) : a+k*exp2(10.0*(u-1.0));
    if (curve==6) {
        if (abs(x)>1.0) return 0.0;
        float y = sqrt(1.0-x*x);
        return risingOut ? a+k*(y+(both ? 1.0 : 0.0)) : a-k*(y-1.0);
    }
    if (curve==7) {
        float s = both ? 2.59490943 : 1.70158;
        return risingOut ? a+k*(x*x*((s+1.0)*x+s)+endVal) : a+k*x*x*((s+1.0)*x-s);
    }
    if (curve==8) {
        if (t==0.0) return a;
        if (t==1.0) return a+d;
        float z = mode==1 ? t : u-1.0;
        float waveVal = molangWave((z-0.075)*6.2831853/0.3,0.0);
        float delta = d*exp2((risingOut ? -10.0 : 10.0)*z)*waveVal;
        return risingOut ? a+(d+(both ? 0.5*delta : delta)) : a-(both ? 0.5*delta : delta);
    }
    return risingOut ? a+k*molangBounce(both ? u-1.0 : t)+(both ? k : 0.0) : a+(k-k*molangBounce(1.0-u));
}
)shader";
}
