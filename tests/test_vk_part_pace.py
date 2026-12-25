"""Part pacing (gfx_vk_exec.c part_pace): a long submission's parts are spread over its estimated draws, never cut below the fixed thresholds."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
import sys; sys.path.insert(0, str(Path(__file__).resolve().parent))
import host_cc   # noqa: E402

ROOT=Path(__file__).resolve().parents[1]

def function(source,declaration):
    start=source.index(declaration);pos=source.index('{',start)+1;depth=1
    while depth:
        depth+=(source[pos]=='{')-(source[pos]=='}');pos+=1
    return source[start:pos]

class PartPace(unittest.TestCase):
    @unittest.skipUnless(shutil.which('cc'),'a host C compiler is required')
    @unittest.skipUnless(host_cc.sanitizers(), 'a host C compiler with ASan and UBSan is required (MinGW has neither)')
    def test_parts_last_to_the_end_of_the_submission(self):
        exe=(ROOT/'nxnative/dm/android/gfx_vk_exec.c').read_text(encoding='utf-8')
        self.assertIn('static int g_pace; static uint64_t g_sub_d0, g_sub_hist[8]; static unsigned g_sub_hn;',exe)
        pace=function(exe,'static uint64_t part_pace(uint64_t floor)')
        target=function(exe,'static inline uint64_t pass_split_target(void)')
        due=function(exe,'static inline int pass_split_due(uint64_t cb_draws)')
        self.assertIn('S.pass_open == 1 && pass_split_due((uint64_t)g_cb_draws) && !S.rast_discard && (!S.daspect || g_psplit_depth)',exe)
        self.assertIn('pass_split_due((uint64_t)g_cb_draws + 1) && (!S.daspect || g_psplit_depth) && vk_cmd_parts_left() > 0',exe)
        code=r"""
#include <assert.h>
#include <stdint.h>
static struct { uint64_t draws; } g_vkst;
static int g_split_gs_depth;
static struct { int daspect; struct { int dt,dw; } ds; const void *sh[3]; } S;
static int parts_left;
static int vk_cmd_parts_left(void){return parts_left;}
static int g_pace; static uint64_t g_sub_d0, g_sub_hist[8]; static unsigned g_sub_hn;
static int g_psplit, g_x_cbdraws;
static unsigned g_split_budget, g_split_continuations;
static uint64_t g_pass_draws;
"""+target+pace+due+r"""
static void check_budget(void) {
    g_psplit=1024; g_x_cbdraws=1024; g_pace=0;
    for (unsigned mode=0;mode<4;mode++) {
        g_split_budget=mode;
        for (g_split_continuations=0;g_split_continuations<4;g_split_continuations++) {
            for (unsigned prev=0;prev<=1536;prev+=127) {
                for (g_pass_draws=0;g_pass_draws<=2200;g_pass_draws++) {
                    uint64_t cb=prev+g_pass_draws+1;
                    int expected=g_pass_draws>=1024;
                    if ((mode&1) && !g_split_continuations)
                        expected=g_pass_draws>=512 && prev+g_pass_draws>=1024;
                    if ((mode&2) && g_split_continuations>=2)
                        expected=g_pass_draws>=2048;
                    assert(pass_split_due(cb)==expected);
                }
            }
        }
    }
    g_split_budget=3; g_split_continuations=0; g_pass_draws=512;
    assert(pass_split_due(1025) && !pass_split_due(1024));
    g_pass_draws=511; assert(!pass_split_due(9000));
    g_psplit=7; g_pass_draws=3; assert(!pass_split_due(100));
    g_pass_draws=4; assert(pass_split_due(100));
    g_psplit=1; g_pass_draws=0; assert(!pass_split_due(100));
    g_pass_draws=1; assert(pass_split_due(100));
    g_psplit=0; assert(!pass_split_due(100));
    g_psplit=-1; assert(!pass_split_due(100));
    g_psplit=1; g_x_cbdraws=0; assert(!pass_split_due(100));
    g_psplit=1024; g_x_cbdraws=1024; g_pass_draws=512;
    g_pace=1; parts_left=3; g_sub_hist[0]=6400;
    assert(!pass_split_due(1599) && pass_split_due(1600));
    g_split_continuations=2; g_pass_draws=2048;
    assert(!pass_split_due(2047) && pass_split_due(2048));
    g_psplit=INT32_MAX; g_pass_draws=INT32_MAX;
    assert(!pass_split_due(UINT32_MAX));
    g_sub_hist[0]=0;
}

int main(void){
 check_budget();
 for (unsigned mask=0;mask<32;mask++) {
     g_psplit=1024;
     g_split_gs_depth=mask&1; S.daspect=mask&2; S.ds.dt=mask&4; S.ds.dw=mask&8; S.sh[2]=(mask&16)?&S:0;
     assert(pass_split_target()==((mask==31)?2048:1024));
 }
 g_split_gs_depth=1; S.daspect=S.ds.dt=1; S.ds.dw=1; S.sh[2]=&S;
 g_psplit=2147483647;
 assert(pass_split_target()==4294967294ULL);
 g_split_gs_depth=0;
 (void)g_sub_hn;
 g_pace=0;parts_left=31;g_sub_hist[0]=12000;assert(part_pace(128)==128);           /* off: the fixed threshold */
 g_pace=1;assert(part_pace(128)==12000/32);                                        /* 12,000 draws over 31 parts and the commit's */
 g_sub_hist[3]=4000;assert(part_pace(128)==12000/32);                              /* the largest of the last eight */
 g_vkst.draws=6000;parts_left=9;assert(part_pace(128)==600);                        /* what is left over what is left */
 assert(part_pace(1024)==1024);                                                    /* never below the threshold */
 g_vkst.draws=13000;assert(part_pace(128)==128);                                   /* past the estimate: the threshold */
 g_vkst.draws=0;parts_left=0;assert(part_pace(128)==128);                          /* no parts left: the caller refuses the cut */
 for(int i=0;i<8;i++){g_sub_hist[i]=0;}parts_left=31;assert(part_pace(512)==512);    /* no estimate yet */
 g_sub_d0=100;g_vkst.draws=100;g_sub_hist[0]=3200;assert(part_pace(64)==100);       /* draws counted from this submission's start */
 return 0;}
"""
        target=ROOT/'target/tests';target.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='part-pace-',dir=target) as t:
            src=Path(t)/'test.c';out=Path(t)/'test';src.write_text(code, encoding='utf-8')
            subprocess.run(['cc','-std=c11','-g','-O1','-Wall','-Wextra','-Werror','-fsanitize=address,undefined','-fno-omit-frame-pointer',str(src),'-o',str(out)],check=True)
            subprocess.run([str(out)],check=True,timeout=15)

if __name__=='__main__':
    unittest.main()
