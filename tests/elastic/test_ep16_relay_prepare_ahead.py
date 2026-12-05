"""Exercise the actual fused early-prepare callback and fallback selection."""
from pathlib import Path
from tests.elastic.test_ubx_ep16 import run_cpp

ROOT = Path(__file__).resolve().parents[2]


def test_actual_prepare_callback_and_original_fallback(tmp_path):
    source = (ROOT / 'deep_ep/include/deep_ep/impls/ep/ubx_dispatch_ep16_send.hpp').read_text()
    callback = source[source.index('template<class Trace>\nstruct Ep16RelayPrepareAhead {'):
                      source.index('template<class Trace>\n__aicore__ inline void SendEp16Mem(')]
    run_cpp(tmp_path, r'''
namespace u=ep16;
struct Trace {};
struct ReadModel {
    int routes=1,segment=2,w=3,epoch=4;
    bool attempted=false,ready=false,pending=false,completed=false;
    unsigned probes=0,waits=0;
    void Run(){assert(!attempted);attempted=true;++probes;pending=ready;}
    bool Complete(){if(!pending)return false;pending=false;completed=true;++waits;return true;}
};
using Ep16RelayReadAhead=ReadModel;
unsigned sourceRecords=0,builds=0,originalReads=0;
ReadModel* active=nullptr;
template<class T>unsigned PrepareEp16Relay(const u::LocalSenderLaunchArgs&,int,int,int,int,T&,bool ready=false){
    ++builds;
    if(ready){assert(sourceRecords>0 && active->completed && !active->pending);}
    else ++originalReads;
    return 7;
}
''' + callback + r'''
int main(){
    for(bool ready:{false,true})for(unsigned tokens:{0U,1U,2U,9U,17U}){
        sourceRecords=builds=originalReads=0;
        u::LocalSenderLaunchArgs args{};Trace trace;
        Ep16RelayPrepareAhead<Trace> state{{1,2,3,4,false,ready},args,trace};active=&state.read;
        for(unsigned i=0;i<tokens;++i){
            ++sourceRecords;state.Run();
            assert(!state.read.pending);
            assert(builds==(ready?1U:0U));
            assert(originalReads==0);
        }
        const unsigned count=state.planned?state.count:PrepareEp16Relay(args,1,2,3,4,trace);
        assert(count==7 && builds==1);
        assert(state.read.probes==(tokens?1U:0U));
        assert(state.read.waits==((tokens && ready)?1U:0U));
        assert(originalReads==((tokens && ready)?0U:1U));
    }
}
''')
