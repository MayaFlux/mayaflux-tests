inline int ls_file_runs = 0;

inline void ls_from_file()
{
    ++ls_file_runs;
    auto tone = MayaFlux::vega.Sine(220.0F, 0.0F) | MayaFlux::Audio;
}
