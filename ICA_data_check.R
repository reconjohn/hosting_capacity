source("./syntax/function.R")
pge <- read_parquet("./data/pge_ica.parquet") 
sce <- read_parquet("./data/sce_ica.parquet") 
sdge <- read_parquet("./data/sdge_ica.parquet") 

names(pge)
pge$GenericPVCapacity_kW %>% mean(.,na.rm=T)
pge$GenericCapacity_no_OpFlex_kW %>% mean(.,na.rm=T)
pge$LoadCapacity_kW %>% mean(.,na.rm=T)

names(sce)
sce1$ica_overall_pv_op_flex %>% 
  as.numeric() %>% mean(.,na.rm=T)
sce$ica_overall_pv %>% mean(.,na.rm=T)
sce$ica_overall_load %>% 
  as.numeric() %>% mean(.,na.rm=T)

names(sdge)
sdge$ICAWOF_PVGENERATION %>% mean(.,na.rm=T)
sdge$ICAWNOF_PVGENERATION %>% mean(.,na.rm=T)
sdge$ICAWOF_UNILOAD %>% mean(.,na.rm=T)
