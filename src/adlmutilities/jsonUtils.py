"""
# These are function developed by me to perform several day to day tasks.
# They are part of the repository adlmutilities, available at the repository
# link below.
#   Author: André Da Luz Moreira
#   Date: 2025.02
#   Repository: https://github.com/deconildo/MyPythonUtilities.git
#   License: Affero-GPL-3.0-or-later
"""
# =============================================================================
# Load packages
# =============================================================================
import numpy as np
import json
from .exceptions import *

# =============================================================================
#
# =============================================================================
def readDataBase(dbPath):
    with open(dbPath, "r") as ff:
        varDict = json.load(ff)
    return varDict

# =============================================================================
#
# =============================================================================
def saveDataBase(dbPath, data):
    with open(dbPath, "w") as ff:
        json.dump(data, ff, indent=4)

# =============================================================================
#
# =============================================================================
def databaseToPythonFile(dataBase, mainDb=None, subItems=True):
    if mainDb is None:
        mainDb = dataBase
    fileLines = []
    for key in dataBase:
        sub = dataBase[key]
        if isinstance(sub, dict) and ("value" in sub or "default_value" in sub):
            try:
                value = extract_dBase_value(key, mainDb)
            except:
                extract_dBase_value(key, dataBase, ts=True)
                print(key)
                print(sub)
                raise DataError("Failed in extracting value")
            if "var_type" in sub:
                vType = sub["var_type"]
            else:
                vType = sub["default_var_type"]

            valString = str(value)
            if vType == "str":
                fileLines.append('%s = "%s"\n' % (key.ljust(20), valString))
            else:
                fileLines.append('%s = %s\n' % (key.ljust(20), valString))


        elif subItems and isinstance(sub, dict):
            newLines = databaseToPythonFile(sub, mainDb=mainDb)
            fileLines += newLines
    fileLines.sort()
    return fileLines


# =============================================================================
#
# =============================================================================
def refreshDbFields(data, exclusions=None, subItems=True, ts=False):
    reqExcl = ("exclusions", "fields")
    if exclusions is None and "exclusions" in data:
        exclusions = data["exclusions"]
        for field in reqExcl:
            if field not in exclusions:
                exclusions.append(field)
    else:
        exclusions = reqExcl

    fields = []
    for key in data:
        if key in exclusions:
            continue
        if subItems and isinstance(data[key], dict):
            refreshDbFields(data[key], exclusions=exclusions, subItems=(key=="variables"), ts=ts)
        fields.append(key)
    data["fields"] = fields

# =============================================================================
# Check mandatory variables
# =============================================================================
def check_mandatory_inputs(data, refreshed=False, raiseError=True):
    if not refreshed:
        refreshDbFields(data)

    fields = data["fields"]
    foundIssue = False
    issues = []
    if "variables" in fields:
        for var in data["variables"]:
            varDb = data["variables"][var]
            if "required" in varDb and varDb["required"] and "value" not in varDb:
                print(varDb)
                issues.append(var)
    else:
        for fd in fields:
            found_issue, sub_issues = check_mandatory_inputs(data[fd], refreshed=True, raiseError=False)
            if found_issue:
                issues.append([fd, sub_issues])

    if len(issues) > 0:
        foundIssue = True

    if foundIssue and raiseError:
        print(issues)
        raise Exception("One or more mandatory inputs not provided.")
    return foundIssue, issues


# =============================================================================
#
# =============================================================================
def find_in_database(varName, dataBase, returnVarDb=False, path=None, subItems=True, first=True):
    if path is None:
        path = []
    found = False
    for key in dataBase:
        if key == "description":
            continue
        elif key == varName:
            found = True
            outDb = dataBase[key]
            break
        elif subItems and isinstance(dataBase[key], dict):
            found, path = find_in_database(
                varName, dataBase[key], path=path,
                subItems=(key!="variables"), first=False
            )
            if found:
                path.append(key)
                break

    if first:
        path.reverse()
    if returnVarDb and found:
        varData = dataBase
        for key in path:
            varData = varData[key]
        varData = varData[varName]
        return True, varData

    return found, path

# =============================================================================
# Add a category to database
# =============================================================================
def add_category_to_database(category, dataBase, description=""):
    dataBase[category] = {
        "description": description,
        "variables" : {}
    }
    refreshDbFields(dataBase)

# =============================================================================
# Set value in database
# =============================================================================
def set_value_in_database(varName, value, dataBase, field=None, category=None, newVar=False, raiseError=False, tgt_path=None, ts=False):
    path = None
    if category is not None:
        if category in dataBase:
            if "variables" in dataBase[category]:
                path = [category, "variables"]
                if varName in dataBase[category]["variables"]:
                    found = True
                else:
                    found = False

    if path is None:
        found, path = find_in_database(varName, dataBase)
    if not found and not newVar and raiseError:
        raise Exception("Key '%s' not found in database" % varName)
    elif not found and not newVar:
        return False

    if not found: # and tgt_path is None:
        if path is not None and len(path)>0:
            pass
        elif tgt_path is not None:
            path = tgt_path
        else:
            path = []

    if "variables" not in path:
        path.append("variables")

    if varName not in path:
        path.append(varName)
    tgtDb = dataBase
    for key in path:
        if key not in tgtDb:
            tgtDb[key] = {}
        tgtDb = tgtDb[key]

    if field is None:
        assign_dBase_value(value, tgtDb)
    else:
        tgtDb[field] = value

    return True

# =============================================================================
#
# =============================================================================
def assign_dBase_value(value, outDict=None):
    doReturn = False
    if outDict is None:
        outDict = {}
        doReturn = True
    elif not isinstance(outDict, dict):
        raise Exception("Invalid database variable")

    vType = str(type(value)).split("<class '")[1].split("'>")[0]
    if "float" in vType:
        vType = "float"
    outDict["var_type"] = vType
    if vType == "numpy.ndarray":
        outDict["shape"] = value.shape
        value = list(value.flatten())
    outDict["value"] = value

    if doReturn:
        return outDict

# =============================================================================
#
# =============================================================================
def extract_dBase_value(varName, dataBase, path=None, ts=False):
    if path is None:
        found, varData = find_in_database(
            varName=varName, dataBase=dataBase, returnVarDb=True
        )
    if ts:
        found, path = find_in_database(varName, dataBase)
        print(found, varData, path)

    if not found:
        raise Exception("Variable not found")

    if "value" in varData:
        value = varData["value"]
    elif "input_value" in varData:
        value = varData["input_value"]
    elif "default_value" in varData:
        value = varData["default_value"]
    else:
        raise Exception("No value found for provided database")
    if ts:
        print(value)
    if isinstance(value, dict) and "formula" in value:
        formulaStr = value["formula"]
        if "dependencies" in value:
            dependencies = value["dependencies"]
            temp_deps = []
            for dI, dd in enumerate(dependencies):
                if ts:
                    print(dd)
                temp_deps.append(
                    extract_dBase_value(dd, dataBase)
                )
                depStr = "temp_deps[%d]"%dI
                formulaStr = formulaStr.replace(dd, depStr)
        value = eval(formulaStr)

    vType = None
    if "var_type" in varData:
        vType = varData["var_type"]
    elif "default_var_type" in varData:
        vType = varData["default_var_type"]

    if vType == "str" and isinstance(value, str):
        pass
    elif vType == "bool" and isinstance(value, bool):
        pass
    elif vType == "int":
        value = int(value)
    elif vType == "float":
        value = float(value)
    elif vType == "numpy.ndarray":
        aShape = varData["shape"]
        value = np.array(value).reshape(aShape)
        if "np_type" in varData:
            npType = varData["np_type"]
            # Not doing anything for now
    elif value is None and vType == "NoneType":
        pass
    else:
        raise Exception("Failed in converting variable")

    return value

# =============================================================================
#
# =============================================================================
def get_var_in_dBase(varName, dataBase, returnBool=False, justCheck=False, path=None):
    if path is None:
        path = []
    found = False
    value = None
    for key in dataBase:
        if key == "description":
            continue
        elif key == varName:
            if not justCheck:
                value = extract_dBase_value(dataBase[key])
            found = True
            break
        elif isinstance(dataBase[key], dict):
            # print(varName, key)
            if justCheck:
                found, path = get_var_in_dBase(varName, dataBase[key], returnBool=True, path=path)
            else:
                found, value, path = get_var_in_dBase(varName, dataBase[key], returnBool=True, path=path)
            if found:
                path.append(key)
                break

    if justCheck:
        return found, path

    if returnBool:
        return found, value, path

    if not found:
        raise Exception("Variable not found")
    return value

# =============================================================================
# END
# =============================================================================
