# Public solubility records for the disagreement follow-up

The search used all 2,932 exclusive decisions whose original strict measurements leave the tenfold threshold unresolved. Their 4,836 unique endpoints are archived in the project by PubChem SID, CID, full InChIKey and isomeric structure. Searches assessed both members in the same documented assay. The archive also reports separately the cases with only one endpoint present. The 100-pair-per-arm draw remains identifiable in the coverage table.

## Search scope

* ChEMBL release 37. The assay-description query retrieved 1,062 assays containing the phrase “kinetic solubility” and all 11,141 of their activity rows across pH values and protocols. The exact-identity query also mapped all 4,836 target keys to 4,738 ChEMBL compound identifiers and retrieved 11 solubility rows in eight assays. This second query used eleven explicit standard-type strings listed in the script, including common ChEMBL spellings of Solubility, Log S and Kinetic_solubility. ChEMBL rejects substring filtering on standard_type. Both passes count only completed, paginated queries. [ChEMBL API](https://www.ebi.ac.uk/chembl/api/data/status.json)
* The replication deposit from Llompart et al., version 1.0, provides 43,397 rows in LogSkin and 5,012 in LogSapp. These curated rows combine earlier studies. LogSkin cites Guha et al. for 36,832 rows and Cheng et al. for 4,243. Both publications used AID 1996 as a source. A further 2,307 rows have no document identifier and the remaining 15 cite two medicinal-chemistry studies. An apparent independent observation requires assay-level provenance. LogSapp lists ChEMBL as the original source on all 5,012 rows. These two databases overlap. The provider distributes the tables under Etalab 2.0. The fetcher retrieves the tables, README and publication metadata. [Replication deposit](https://doi.org/10.57745/ANHVUS) · [Guha et al.](https://doi.org/10.1016/j.bmc.2011.05.005) · [Cheng et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC3047290/)
* The primary structure comparison uses RDKit to compare the full InChIKey and canonical isomeric SMILES against the target. It excludes multicomponent substances and potential stereogenic elements left unspecified in the structure. The sensitivity counts include full-structure matches with unassigned stereochemistry and connectivity-only candidates. The compilation search uses the original SMILES field (SMILES_ORI), since some cleaned representations omit stereochemical annotations.
* Public pagination, identifiers and row counts define the scope. Measurements absent from these indexes or behind other assay labels can remain undiscovered. An identifier annotation in ChEMBL can originate from unrelated bioactivity screens and by itself supplies no solubility measurement.

## Reproduction

Run from the experiment directory using a Python environment containing RDKit and requests.

```bash
python src/remeasure_chembl_fetch.py chembl
python src/remeasure_chembl_fetch.py compilation
python src/remeasure_chembl_identity.py
python src/remeasure_chembl_sourcecheck.py
python src/remeasure_chembl_screen.py
python src/remeasure_chembl_sensitivity.py
sha256sum --check --ignore-missing outputs/remeasure_chembl/snapshot.sha256
```

The commands download the underlying API batches and source tables from the providers. The release metadata and snapshot.sha256 identify the original search. Compare the retrieved hashes with this list before interpreting a repeat search as a reproduction. The checksum command checks records present locally. Historical metadata requests outside the screening inputs appear in the original inventory. In coverage.csv, “both_any_assays” requires both endpoint structures to occur in a source and “both_same_assay_or_document” also requires the same identifier. For the compilation a document can contain multiple assays, so the latter is a discovery criterion pending original-protocol review. Candidate endpoint records carry accessions, units, qualifiers and assay descriptions where available. Candidate complete pairs are retained separately for protocol adjudication. See the frozen external measurement protocol for physical-condition criteria and treatment of uncertainty.

## Independent six-hour measurements

Four cases share the full standard InChIKeys of both measured compounds across alternative thiol/thione drawings. The structures map to compounds 21, 24, 25 and 28 in the original publication. Its Table 2 reports their aqueous solubilities as 21.3, 4.2, 8.0 and 31.2 µg/mL, respectively, consistent with all four ChEMBL records. The paper explicitly attributes its method to reference 48. That source describes 150 µM final solute in 100 mM phosphate at pH 7.4, room temperature and six hours of incubation. The six-hour endpoint falls outside the prespecified 18–24 hours even when accepting the tautomer correspondence. Individual molecular weights were used to convert each concentration to molar units. The lone history-only pair differed 1.31-fold. The three similarity-only pairs differed 2.95-, 7.38- and 5.62-fold. All four are outside the random 200-pair sample and share molecules. They give four laboratory observations at six hours and impose no bound on the original overnight values. See six_hour_tautomer_sensitivity.csv for activity and pair identifiers. [Experimental Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC7769008/#T2) · [Published procedure](https://pmc.ncbi.nlm.nih.gov/articles/PMC8274818/)
