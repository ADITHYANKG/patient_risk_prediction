

SELECT  
    p.Patient_id,c.Sugar_Claimant_ID,
    p.Patient_Medical_Record_No,
    c.Claimant_id,
    p.Patient_SSN,
    s.Ssdi_Date_of_Onset,
    s.Ssi_Date_of_Onset,
    s.ssdi_approved_onset_date_c,
    s.ssdi_date_of_onset_ssoffice_c,
    s.allegeddateofonset_c,
    s.ssi_approved_date_of_onset_c,
    p.Patient_Admit_Date,
    p.Datasource_Id,
    p.Patient_First_Name,
    p.Patient_Last_Name,
    p.Patient_DOB,
    p.Patient_Disch_Date,
    p.Patient_Type,
    p.Patient_Drg_Bill_No_1,
    p.Patient_DRG_Bill_No_2,
    p.Patient_DRG_Bill_No_3,
    p.Patient_DRG_Bill_No_4,
    p.Patient_Fin_Class,
    p.Patient_Ins_Plan_Name_1,
    p.Patient_Ins_Plan_Name_2,
    p.Patient_Ins_Plan_Name_3,
    p.Patient_Ins_Plan_Name_4,
    p.Patient_Tot_Charges,
    p.Patient_Diag_Code_1,
    p.Patient_Diag_Code_2,
    p.Patient_Diag_Code_3,
    p.Patient_Diag_Code_4,
    p.Patient_Diag_Code_5,
    p.Patient_Sex
INTO #temp2
FROM patient p
INNER JOIN claimant c
    ON p.Patient_SSN = c.SSN
INNER JOIN SugarClaimants s
    ON c.Sugar_Claimant_ID = s.Sugar_Claimant_ID
WHERE p.Datasource_Id = 102
  AND c.System_id = 102
  AND c.Case_Status = 'awarded';



SELECT
    Patient_id,
    Sugar_Claimant_ID,
    Patient_Medical_Record_No,
    Claimant_id,
    Patient_SSN,
    Ssdi_Date_of_Onset,
    Ssi_Date_of_Onset,

    -- Final SSDI approved onset date with full fallback
    COALESCE(
        NULLIF(ssdi_approved_onset_date_c, ''),
        NULLIF(ssi_approved_date_of_onset_c, ''),
        NULLIF(allegeddateofonset_c, '')
    ) AS ssdi_approved_onset_date_c,

    ssdi_date_of_onset_ssoffice_c,
    allegeddateofonset_c,
    ssi_approved_date_of_onset_c,
    Patient_Admit_Date,
    Datasource_Id,
    Patient_First_Name,
    Patient_Last_Name,
    Patient_DOB,
    Patient_Disch_Date,
    Patient_Type,
    Patient_Drg_Bill_No_1,
    Patient_DRG_Bill_No_2,
    Patient_DRG_Bill_No_3,
    Patient_DRG_Bill_No_4,
    Patient_Fin_Class,
    Patient_Ins_Plan_Name_1,
    Patient_Ins_Plan_Name_2,
    Patient_Ins_Plan_Name_3,
    Patient_Ins_Plan_Name_4,
    Patient_Tot_Charges,
    Patient_Diag_Code_1,
    Patient_Diag_Code_2,
    Patient_Diag_Code_3,
    Patient_Diag_Code_4,
    Patient_Diag_Code_5,
    Patient_Sex
INTO #temp4
FROM #temp2;


    select distinct Sugar_Claimant_ID from #temp4 where ssdi_approved_onset_date_c is NULL and 
    ssdi_date_of_onset_ssoffice_c <> ''
order by Patient_Medical_Record_No desc


  select * from #temp2 where ssdi_approved_onset_date_c is not NULL and ssdi_approved_onset_date_c <> ''
  order by Patient_Medical_Record_No desc

  declare @period as INT
  select
  Claimant_id,
  @period as Period,
  Patient_Medical_Record_No,
    Patient_SSN as SSN,
    Patient_DOB,
    Patient_Admit_Date,
    ssdi_approved_onset_date_c,
    Patient_Type,
    Patient_Diag_Code_1,
    Patient_Diag_Code_2,
    Patient_Diag_Code_3,
    Patient_Diag_Code_4,
    Patient_Diag_Code_5,
    Patient_Drg_Bill_No_1,
    Patient_DRG_Bill_No_2,
    Patient_DRG_Bill_No_3,
    Patient_DRG_Bill_No_4,
    Patient_Ins_Plan_Name_1,
    Patient_Ins_Plan_Name_2,
    Patient_Ins_Plan_Name_3,
    Patient_Ins_Plan_Name_4,
    Patient_Fin_Class,
    Patient_Tot_Charges,
    Patient_Sex,
    @period as ageAtAdmit,
    @period as isMedicare,
    @period as isMedicaid,
    @period as Under65_At_Admit,
    @period as isOpen,
    @period as isAwarded,
    @period as Disabled
    from #temp4 where ssdi_approved_onset_date_c is not null order by Patient_Medical_Record_No desc


    select distinct patient_medical_record_no from #temp4

    select * from visit_info where isAwarded <> 1
    order by Patient_Medical_Record_No desc

    select count(*) from visit_info where isAwarded <> 1 order by Patient_Medical_Record_No desc



    select count(*) from sugarclaimants where status = 'awarded' and system = 'hartford healthcare' 