

single <- read_parquet("./data/final_joined_properties.parquet") 
single$geometry <- st_as_sfc(single$geometry)
single <- st_as_sf(single) %>% 
  dplyr::select("type", "household_units", "GEOID") %>% 
  dplyr::rename(unit = "household_units") %>% 
  mutate(geometry = st_centroid(geometry))

single %>% 
  st_drop_geometry() %>% View


multi <- read_parquet("./data/final_multi.parquet") 
multi$geometry <- st_as_sfc(multi$geometry)
multi <- st_as_sf(multi) %>% 
  dplyr::select("type", "household_units", "GEOID") %>% 
  dplyr::rename(unit = "household_units") %>% 
  mutate(geometry = st_centroid(geometry))

multi %>% 
  st_drop_geometry() %>% View

  
zil <- rbind(single, multi)

# library(arrow)
# # Convert geometry to WKB explicitly
# wkb <- st_as_binary(st_geometry(zil))
# 
# # Convert <WKB> to a plain list of raw vectors
# wkb_list <- lapply(wkb, identity)
# 
# # Drop sf class so geometry becomes a plain list-column
# zil_df <- st_drop_geometry(zil)
# 
# # Add WKB back as a column
# zil_df$geometry <- wkb_list
# 
# # Write Parquet
# write_parquet(
#   zil_df,
#   "./derived/updated_zil.parquet",
#   compression = "zstd"
# )

# big_unit <- zil %>% 
#   filter(unit > 500) 

# st_write(
#   big_unit,
#   "./derived/big_unit.parquet.gpkg"
# )
  

count_by_tract <- zil %>% 
  st_drop_geometry() %>% 
  group_by(GEOID) %>% 
  summarise(zil_est = sum(unit))

# z_co <- zillow %>% 
#   st_drop_geometry() %>% 
#   group_by(GEOID) %>% 
#   summarise(sum_pre = sum(unit, na.rm = T),
#             count_pre = n())
#   

# ca_hh <- get_acs(
#   geography = "tract",
#   variables = "B11001_001",
#   state = "CA",
#   year = 2022,        # or 2023 if available
#   geometry = TRUE,    # include tract polygons
#   cache_table = TRUE
# )
# 
# st_write(
#   ca_hh %>%
#     dplyr::select(GEOID, estimate, geometry),
#   "./derived/CA_geoid.gpkg", append = F
# )

ca_hh <- st_read("./derived/CA_geoid.gpkg")
# 
# tp <- ca_hh %>% filter(GEOID == "06073018700") 
# 
# plot(tp)
# mapview(tp)
# mapview(ca_hh)


hh_comp <- ca_hh %>% 
  dplyr::select(GEOID, estimate) %>% 
  left_join(count_by_tract, by = "GEOID") 

names(hh_comp)

# ACS vs. estimate
hh_comp %>% 
  gather(key, value, estimate, zil_est) %>% 
  
  ggplot() +
  geom_sf(aes(fill = value), color = NA) +
  facet_wrap(~key) +
  scale_fill_viridis_c(trans = "sqrt") +
  theme_minimal()


hh_comp %>% 
  ggplot(aes(x = zil_est, y = estimate)) +
  geom_point() +
  geom_smooth(method = "lm", se = FALSE, color = "blue") +
  geom_abline(intercept = 0, slope = 1, color = "red", linetype = "dashed")

summary(hh_comp)


### investigation
outlier <- hh_comp %>% 
  filter(zil_est > 5000) %>% 
  pull(GEOID)

outl <- ca_hh %>% filter(GEOID %in% outlier)

mapview(outl)


